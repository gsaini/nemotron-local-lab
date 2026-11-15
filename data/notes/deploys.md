# Deploying

## When

Deploys to production are allowed Monday to Thursday, 09:00 to 16:00. No deploys on Fridays, on public
holidays, or during the last two working days of the month, when finance runs month-end reports.

## How

Merge to main, wait for CI to pass, then run the "promote" job. Promote rolls out to 5% of traffic for
15 minutes, then to everyone if the error rate stays under 1%.

## Rolling back

Run the "rollback" job. It returns to the previous release in about two minutes. You don't need anyone's
approval to roll back.
