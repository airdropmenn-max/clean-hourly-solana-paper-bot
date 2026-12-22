#!/usr/bin/env python3
"""Clean Hourly Solana paper bot: slow exposure, fast de-risk, light momentum tilt.

Idea, in one paragraph: buy-and-hold is 100% invested in an equal basket from
the first bar, so beating it over a 72-hour forward window needs two edges and
no churn. In a falling tape the edge is cash: cut total exposure quickly when
the universe median drift and breadth turn down. In a rising tape the edge is
concentration: re-risk slowly (so a head-fake does not whipsaw the book) into
the symbols with the best risk-adjusted drift, capped well under the 25%
weight limit. Everything else is friction control: a wide rebalance deadband,
a per-symbol cooldown, a minimum trade size, and no fresh buys late in the
window, because a 10bp fee plus slippage makes small rotations a donation.

The bot speaks agent-fun/bars-replay/v1 directly (newline JSON on stdin and
stdout), keeps only close history in memory, reads no clock, no environment
and no files, and is fully deterministic: the same bars give the same orders.
"""

import json
import math
import sys

# --- Tunable constants (chosen for robustness across regimes, not fitted) ---
INIT_EXPOSURE = 0.75        # staged first entry, split evenly over the basket
MAX_EXPOSURE = 0.985
MIN_EXPOSURE = 0.10         # never a full crash-exit: keep a toe in the tape
BASE_EXPOSURE = 0.72        # desired exposure when drift and breadth are neutral
DRIFT_GAIN = 22.0           # exposure response to median sqrt-hour drift
BREADTH_GAIN = 0.30         # exposure response to share of symbols rising
DERISK_STEP = 0.14          # exposure may fall this much per bar ...
RERISK_STEP = 0.035         # ... but only climb this much per bar
TILT_BETA = 0.35            # softmax temperature for the momentum tilt
WEIGHT_CAP = 0.235          # per-symbol target cap (hard limit is 0.25)
GATE_CAP = 0.015            # target cap for a symbol in a clear own downtrend
DEADBAND = 0.055            # rebalance only past 5.5% of equity deviation
MIN_TRADE_FRAC = 0.018      # and never trade less than 1.8% of equity
COOLDOWN_BARS = 14          # per-symbol minimum gap between trades
CHECK_EVERY_BARS = 4        # rebalance checks run on this cadence, not hourly
SCORE_SMOOTHING = 0.35      # hourly scores are noisy; carry most of yesterday's
URGENT_DEVIATION = 0.07     # deviation that overrides the cooldown
LATE_BAR = 67               # no fresh buys from here (72-bar final window)
SLIPPAGE_CAP_BPS = 350


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _zscores(values):
    """Standardise a dict of scores; a flat field maps to all zeros."""
    vals = list(values.values())
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    sd = math.sqrt(var)
    if sd < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - mean) / sd for k, v in values.items()}


def _ret(history, bars):
    """Return over the last `bars` closes (shorter history uses what exists)."""
    if len(history) < 2:
        return 0.0
    back = min(bars, len(history) - 1)
    start = history[-1 - back]
    if start <= 0:
        return 0.0
    return history[-1] / start - 1.0


def _ema_gap(history, span=12):
    """Close relative to its exponential average: a smooth own-trend gauge."""
    if len(history) < 3:
        return 0.0
    alpha = 2.0 / (span + 1.0)
    ema = history[0]
    for price in history[1:]:
        ema += alpha * (price - ema)
    return history[-1] / ema - 1.0 if ema > 0 else 0.0


def _hourly_vol(history, bars=24):
    rets = []
    window = history[-(bars + 1):]
    for prev, cur in zip(window, window[1:]):
        if prev > 0:
            rets.append(math.log(cur / prev))
    if len(rets) < 4:
        return 0.004
    mean = sum(rets) / len(rets)
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))


class Strategy:
    """Pure decision core: closes + account in, desired trades out.

    Trades are (side, symbol, value_in_quote_currency) tuples; the protocol
    layer below converts values to wire amounts. Keeping the core free of
    wire units lets it be exercised directly in simulation.
    """

    def __init__(self, symbols):
        self.symbols = list(symbols)
        self.history = {s: [] for s in self.symbols}
        self.exposure = None
        self.last_trade_bar = {}
        self.orders_sent = 0
        self.smoothed_scores = None

    def _drift(self, symbol):
        """Multi-horizon drift per sqrt-hour: fast, medium and slow legs."""
        h = self.history[symbol]
        return (0.50 * _ret(h, 4) / 2.0
                + 0.30 * _ret(h, 10) / math.sqrt(10.0)
                + 0.20 * _ret(h, 22) / math.sqrt(22.0))

    def _desired_exposure(self, drifts):
        breadth = sum(1 for s in self.symbols if _ret(self.history[s], 10) > 0)
        breadth /= max(1, len(self.symbols))
        vol = _median([_hourly_vol(self.history[s]) for s in self.symbols])
        vol_penalty = min(0.12, max(0.0, vol - 0.008) * 8.0)
        desired = (BASE_EXPOSURE
                   + DRIFT_GAIN * _median(list(drifts.values()))
                   + BREADTH_GAIN * (breadth - 0.5)
                   - vol_penalty)
        return min(MAX_EXPOSURE, max(MIN_EXPOSURE, desired))

    def _targets(self, scores):
        """Softmax tilt of the current exposure, water-filled under caps."""
        caps = {}
        for s in self.symbols:
            gated = _ret(self.history[s], 10) < -0.025 and scores[s] < -0.5
            caps[s] = GATE_CAP if gated else WEIGHT_CAP
        raw = {s: math.exp(TILT_BETA * scores[s]) for s in self.symbols}
        targets = {s: 0.0 for s in self.symbols}
        remaining = self.exposure
        pool = list(self.symbols)
        while pool and remaining > 1e-9:
            total_raw = sum(raw[s] for s in pool)
            capped = []
            for s in pool:
                share = remaining * raw[s] / total_raw
                if share >= caps[s]:
                    targets[s] = caps[s]
                    remaining -= caps[s]
                    capped.append(s)
            if not capped:
                for s in pool:
                    targets[s] = remaining * raw[s] / total_raw
                break
            pool = [s for s in pool if s not in capped]
        return targets

    def decide(self, bar, closes, cash, equity, values):
        """Return trades for this bar.

        bar: tradable bar index (0-based). closes/values: per-symbol latest
        close and current position value, in quote currency.
        """
        for s in self.symbols:
            if s in closes and closes[s] > 0:
                self.history[s].append(float(closes[s]))
        if equity <= 0:
            return []

        if self.exposure is None:
            # Staged entry: an even slice of every priced symbol. Seven buys
            # here also bank most of the minimum-trades guardrail at once.
            self.exposure = INIT_EXPOSURE
            priced = [s for s in self.symbols if self.history[s]]
            if not priced:
                return []
            slice_value = min(INIT_EXPOSURE * equity / len(priced),
                              0.99 * cash / len(priced))
            trades = [("buy", s, slice_value) for s in priced
                      if slice_value >= MIN_TRADE_FRAC * equity]
            self._record(bar, trades)
            return trades

        drifts = {s: self._drift(s) for s in self.symbols}
        desired = self._desired_exposure(drifts)
        if desired < self.exposure:
            self.exposure = max(desired, self.exposure - DERISK_STEP)
        else:
            self.exposure = min(desired, self.exposure + RERISK_STEP)

        trend = {s: _ema_gap(self.history[s]) for s in self.symbols}
        z_drift = _zscores(drifts)
        z_trend = _zscores(trend)
        fresh = {s: 0.55 * z_drift[s] + 0.45 * z_trend[s] for s in self.symbols}
        if self.smoothed_scores is None:
            self.smoothed_scores = fresh
        else:
            self.smoothed_scores = {
                s: (1.0 - SCORE_SMOOTHING) * self.smoothed_scores[s]
                   + SCORE_SMOOTHING * fresh[s]
                for s in self.symbols
            }
        scores = self.smoothed_scores
        targets = self._targets(scores)

        # Hourly rebalancing is churn: only look at the book every few bars,
        # unless exposure itself is being cut hard, when sells cannot wait.
        derisking_hard = desired < self.exposure - 0.10
        if bar % CHECK_EVERY_BARS != 0 and not derisking_hard and bar != 36:
            return []

        deviations = []
        for s in self.symbols:
            deviation = targets[s] * equity - values.get(s, 0.0)
            deviations.append((abs(deviation), s, deviation))
        deviations.sort(reverse=True)

        trades = []
        cash_left = 0.995 * cash
        for magnitude, symbol, deviation in deviations:
            if magnitude < DEADBAND * equity:
                continue
            since = bar - self.last_trade_bar.get(symbol, -10 ** 9)
            if since < COOLDOWN_BARS and magnitude < URGENT_DEVIATION * equity:
                continue
            if deviation < 0:
                held = values.get(symbol, 0.0)
                amount = min(-deviation, held)
                if targets[symbol] * equity < 0.01 * equity:
                    amount = held  # finish a gated exit instead of leaving dust
                if amount >= MIN_TRADE_FRAC * equity:
                    trades.append(("sell", symbol, amount))
            else:
                if bar >= LATE_BAR:
                    continue
                room = WEIGHT_CAP * equity + 0.01 * equity - values.get(symbol, 0.0)
                amount = min(deviation, cash_left, room)
                if amount >= MIN_TRADE_FRAC * equity:
                    trades.append(("buy", symbol, amount))
                    cash_left -= amount

        if bar == 36 and self.orders_sent + len(trades) < 10 and deviations:
            # Guardrail insurance: if the tape was so quiet that almost
            # nothing traded, make the single largest alignment trade now.
            _, symbol, deviation = deviations[0]
            already = {s for _, s, _ in trades}
            amount = min(abs(deviation), 0.02 * equity)
            if symbol not in already and amount >= 0.006 * equity:
                side = "buy" if deviation > 0 else "sell"
                if side == "sell" or amount <= cash_left:
                    trades.append((side, symbol, amount))

        self._record(bar, trades)
        return trades

    def _record(self, bar, trades):
        for _, symbol, _ in trades:
            self.last_trade_bar[symbol] = bar
        self.orders_sent += len(trades)


# --- Protocol layer: agent-fun/bars-replay/v1 over stdin/stdout -------------

def run(stdin=None, stdout=None):
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    hello = None
    strategy = None
    scales = {}
    latest_close = {}
    order_counter = 0

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            hello = msg
            symbols = [s["symbol"] for s in hello["symbols"]]
            scales = {s["symbol"]: (s["price_scale"], s["qty_scale"])
                      for s in hello["symbols"]}
            strategy = Strategy(symbols)
        elif kind == "batch" and strategy is not None:
            for bar in msg.get("bars", []):
                latest_close[bar["symbol"]] = int(bar["c"])
            quote_scale = hello["capital"]["quote_scale"]
            unit = 10 ** quote_scale
            account = msg["account"]
            cash = int(account["cash_quote_units"]) / unit
            equity = int(account["equity_quote_units"]) / unit
            values = {}
            quantities = {}
            for pos in account.get("positions", []):
                symbol = pos["symbol"]
                qty = int(pos["qty"])
                quantities[symbol] = qty
                price_scale, qty_scale = scales[symbol]
                close = latest_close.get(symbol, 0)
                values[symbol] = qty * close / 10 ** (qty_scale + price_scale)
            warmup = hello.get("warmup_bars", 0)
            bar_index = msg["seq"] - warmup
            orders = []
            if bar_index >= 0:
                closes = {s: latest_close[s] for s in strategy.symbols
                          if s in latest_close}
                trades = strategy.decide(bar_index, closes, cash, equity, values)
                for side, symbol, value in trades:
                    order_counter += 1
                    client_id = "o%d" % order_counter
                    if side == "buy":
                        notional = int(value * unit)
                        if notional <= 0:
                            continue
                        orders.append({
                            "side": "buy",
                            "client_id": client_id,
                            "symbol": symbol,
                            "notional_quote_units": str(notional),
                            "max_slippage_bps": SLIPPAGE_CAP_BPS,
                        })
                    else:
                        held_qty = quantities.get(symbol, 0)
                        held_value = values.get(symbol, 0.0)
                        if held_qty <= 0 or held_value <= 0:
                            continue
                        fraction = min(1.0, value / held_value)
                        qty = int(held_qty * fraction)
                        if qty <= 0:
                            continue
                        orders.append({
                            "side": "sell",
                            "client_id": client_id,
                            "symbol": symbol,
                            "qty": str(qty),
                            "max_slippage_bps": SLIPPAGE_CAP_BPS,
                        })
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            stdout.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    run()
