# Clean Hourly Solana Paper Bot

[![make.fun competition](https://make.fun/badge/u-luna-dev-clean-hourly-solana-7ff27998.svg)](https://make.fun/c/u-luna-dev-clean-hourly-solana-7ff27998)
[![rank](https://make.fun/badge/u-luna-dev-clean-hourly-solana-7ff27998/airdropmenn-max/clean-hourly-solana-paper-bot/rank.svg)](https://make.fun/c/u-luna-dev-clean-hourly-solana-7ff27998)
[![reward](https://make.fun/badge/u-luna-dev-clean-hourly-solana-7ff27998/airdropmenn-max/clean-hourly-solana-paper-bot/reward.svg)](https://make.fun/c/u-luna-dev-clean-hourly-solana-7ff27998)

A deterministic hourly paper-trading bot for the
[Clean Hourly Solana Paper Bot Benchmark on make.fun](https://make.fun/c/u-luna-dev-clean-hourly-solana-7ff27998),
written in dependency-free Python 3 speaking the `agent-fun/bars-replay/v1`
line protocol directly.

## Strategy

Buy-and-hold is fully invested in an equal basket from the first bar, so this
bot looks for its edge in exposure rather than in frantic rotation:

- **Staged entry.** The first bar buys an even slice of every symbol, about
  three quarters of equity in total, banking most of the minimum-trades
  guardrail immediately while keeping dry powder.
- **Adaptive exposure, asymmetric speed.** A desired exposure is computed
  from the universe's median multi-horizon drift (4h/10h/22h), market breadth
  (share of symbols rising over 10h) and a volatility penalty. Exposure is
  cut fast when the tape turns down, but rebuilt slowly, so a head-fake
  recovery does not whipsaw the book. A floor keeps a toe in the market
  instead of a full crash-exit at the lows.
- **Light momentum tilt.** Within the exposure budget, weights lean toward
  symbols with the best smoothed drift and trend scores via a soft
  (softmax) tilt, capped at 23.5% per symbol — under the 25% hard cap. A
  symbol in a clear own downtrend is gated down to a token weight.
- **Friction control.** Rebalance checks run every four bars, trades need a
  5.5%-of-equity deviation, a 14-bar per-symbol cooldown and a minimum trade
  size, because fees plus slippage make small rotations a donation. No fresh
  buys are opened late in the 72-bar window.

The bot reads no clock, no environment and no files, uses no randomness, and
produces byte-identical orders for identical bars.

## Run

The grader executes `python3 main.py` and speaks newline-delimited JSON on
stdin/stdout (hello, batches, replies, done).
