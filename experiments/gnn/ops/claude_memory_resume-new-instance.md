---
name: resume-new-instance
description: "Exp1 queue stopped 2026-11-19 to move to a cheaper instance; resume via Our_Pipeline/RESUME_HERE.md"
metadata:
  type: project
---

On 2026-11-19 22:45 UTC the user stopped the [[gnn-swap-exp1]] queue (227/276 jobs, 11/60 seeds) to copy everything to a
cheaper instance. Resume: `bash /workspace/Our_Pipeline/experiments/gnn/resume_on_new_instance.sh --check`, then without
--check. **Why:** cost. **How to apply:** on a new instance read /workspace/Our_Pipeline/RESUME_HERE.md first; note the
GPU change in the report.
