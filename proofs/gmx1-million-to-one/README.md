# GMX1 Million-to-One Public Proof

This directory contains the public-safe proof artifacts for the measured GMX1
operational-memory run.

## Measured result

- Raw committed archive: `255174651` bytes across `187` files
- Incremental capsule: `78` bytes
- Payload ratio: `3271469.884615:1`
- Complete declared decoder: `126526166` bytes
- Standalone ratio: `2.016773:1`
- Amortized ratio at `1000` corpora: `2015.531235:1`
- Recovery tests: `11/11`
- Qualified effective million-to-one: `true`

## Files

- `n918-operational-memory.gmx`: 78-byte thin GMX1 capsule
- `n918-gmx1-public-decoder-1.gmd`: public decoder source/data/state bundle
- `benchmark.public.json`: full three-ratio and recovery report
- `corpus-commitment.json`: aggregate Merkle commitment with private paths redacted
- `checksums.sha256`: hashes for all proof artifacts

## Privacy and claim boundary

The conversation blobs and private memory registry are intentionally excluded.
The public artifacts prove the byte-level capsule format, bind the capsule to the
public decoder and aggregate corpus root, expose all ratio accounting, and ship
the validation state. Recomputing the cold-store root from original conversations
requires authorized access to those private source blobs.

This is an effective operational-memory payload result, not a claim that 78 bytes
reconstruct every transcript without the declared decoder and cold store.
