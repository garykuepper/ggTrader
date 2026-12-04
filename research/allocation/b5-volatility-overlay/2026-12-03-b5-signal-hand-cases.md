# B5 synthetic volatility signal hand cases

The synthetic calendar declares 273 ordered regular-close sessions. Each return ends
at the next declared session, giving 272 close-to-close returns. Each return is
available at its session's 16:00 Eastern close. The first return index is zero.
Put a pulse of 1/8 at indices 19, 40, and every 21 thereafter through 271, with
zero elsewhere. Each complete 21-return window has exactly one pulse.

With a pulse of size (a), the mean is (a/21). The sum of squared deviations
is ((20a/21)^2 + 20(a/21)^2 = 20a^2/21). Dividing by 20 and multiplying by
252 gives an annualized sample variance of (12a^2).

- With 272 closes, there are only 251 estimates. No weight is available.
- With all 273 closes and the final pulse raised to 1/4, the first 251 estimates
  equal 3/16 and the last equals 3/4. The median of 252 values is 3/16 and
  the SPY weight is 1/4.
- Lowering only the final pulse to 1/16 gives a last estimate of 3/64. The
  median remains 3/16, so the uncapped weight is 4 and the capped weight is 1.
- Appending 147 returns whose periodic pulses are all 1/4 after the high-pulse
  case gives 251 low estimates followed by 148 high estimates. The expanding
  median is still 3/16 and the final weight is 1/4. A median of only the latest
  252 estimates would be 3/4.
- Evaluating before the decision date's 20:00 Eastern cutoff yields no weight.
  Evidence at 20:00 is eligible and evidence afterward is too late.
- Appending future sessions, including a malformed future return, cannot change
  the result at the original cutoff. Missing or out-of-order rows, unavailable
  evidence and zero or nonfinite variance stop the calculation.

The calendar and return inputs are invented. The checked calculation begins
with supplied total returns and does not derive them from closes or corporate
actions.

## Synthetic check results

The fixture matched the variance, median and weights above. It also rejected
an extra return on the decision date and showed that future return values and
release times could not change the earlier result. All 19 signal checks passed
among 78 B5 study tests under the shared 4G wrapper. These checks use a fixed
16:00 Eastern close on each synthetic session and require each return by its
own session cutoff. Self-reviewed. Historical release evidence, complete return
construction and execution and accounting integration remain open.
