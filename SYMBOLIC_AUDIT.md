# Post-search symbolic audit

The 1,440 archived native searches used a 20-second budget after warmup.
Symbolic assessment ran after search, on the stored candidates. A candidate
must first pass the numerical error limits on both held-out splits. Strict
recovery also requires an accepted symbolic structural match or identity.
Matching structures can include fitted coefficients within 1% relative error.

The original one-second symbolic check timed out on 175 eligible candidates.
The extended audit allows up to 60 seconds to perform the same symbolic checks.
For cases that reach that limit, the interval follow-up completes the structural
checks and evaluates the candidate and reference at a frozen held-out point
using outward interval bounds. A residual interval that excludes zero rules
out exact identity at that point. The released audit resolves all 175
candidates and confirms no additional strict recoveries.

The two receipts in [results/audit](results/audit) index the method, task,
seed, and frontier position for every audited candidate. The extended
receipt records the timed check. The interval receipt records the held-out
split, zero-based input row, and enclosing residual interval for each
counterexample. The [protocol record](protocol.json) gives the receipt
checksums and the archived and reconstructed audit counts.

## Verify the released audit

```sh
python -m pip install -r requirements.txt
python bank/validate_bank.py --bank-root bank --split blind --spec bank/blind/sealed_spec.json
python scripts/check_audit.py
python scripts/audit_counterexamples.py results/audit/extended-symbolic.json interval-replay.json
cmp interval-replay.json results/audit/interval-counterexamples.json
```

To rerun the timed part of the audit on the same 175 expressions, use
`python scripts/audit_symbolic.py extended-replay.json --receipt results/audit/extended-symbolic.json --workers 4`.
The division between the timed check and the interval follow-up can vary
with the runtime environment.
