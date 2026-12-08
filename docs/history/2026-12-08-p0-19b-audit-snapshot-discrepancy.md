# P0.19b audit snapshot discrepancy investigation

**Date:** 2026-12-08 UTC. **Disposition:** transient shorter-prefix observation; cause unknown; scoring remains disabled.

At 15:11 one invocation of the pinned integrity auditor reported 37 Inkling rows with SHA-256 `a313b1f57353fce459d9f6039a360aafba88401e73129da657e92817182ba9db`. A hash check showed that value exactly matched the first 37 lines of the current response file. Repeated audits returned 45 rows at 15:12 (hash `b53c3ebdeaf5a127c442e318f28c66c050c7b7a3de9411d1e559944d8a0a0654`) and 46 rows at 15:16 (hash `71f2edc6bbc6525e269d04d855804de0a13bef25fdc6b3653cfc97377693b65b`). Both complete snapshots passed every integrity check; Qwen4 arms remained 100/100.

At follow-up, runner PID 442520 and Inkling server PID 530831 had not restarted. `/proc` and `lsof` showed the runner as the only open writer on the response file, inode 814197; the pinned runner opens the response file once and writes line-buffered JSONL records. The file was 46 lines and 100,951 bytes at 15:14. The shorter-prefix observation was not reproduced. Because no file metadata was captured at the exact 15:11 observation and the confirmed writer path is append-only, the transient discrepancy's cause is unresolved. The investigation does not claim recovery, data loss, or a benign race.

No response was edited or removed, and no process was stopped. Continue to require complete arm files and a stable, successful integrity audit before scoring. Do not use the 37-row snapshot as a score or final arm result.

Evidence: [15:11/15:12/15:16 audit results](2026-12-08-p0-19b-live-integrity-1512.md), [runner source copy used for write-path inspection](evidence/2026-12-08-p0-19b-runner-write-path.txt), and [latest 46-row audit](evidence/2026-12-08-p0-19b-live-audit-151624Z.json).
