# FINAL-E6 evidence consolidation

All figures and tables derive from pinned archived outputs; no new inference or training. Internal test operating-point metrics reconstructed; AP retained from the original non-COCO evaluator. E1 group contrasts and factorial effects recomputed. SCUT count and paired metrics recalculated; head annotations vs body predictions. Indoor raw detection and fixed orientation diagnostics reconstructed, tracker aggregate accounting checked; no independent HOTA/IDF1 reconstruction from private trajectories. E4 temporal run statistics are reported from the private receipt audit; they cannot be independently reconstructed from the review archive. E5 timing distributions reconstructed from per-frame measurements, loop FPS and allocator measurements retained as recorded. The E5 mean matched ratio differs from ratio of grand means.

## Scope and limitations

Four internal recording groups; W01/W02 are from one recording, W02 model-assisted labels are not verified ground truth. Historical training membership is not fully authenticated. IndoorCrowd is a restricted clean-window offline evaluation, not an official leaderboard: 500 unique frames, primary and diagnostic cohorts overlap, cadence unresolved. SCUT Part B has a duplicate and audit exclusions; no threshold tuning. E4 private visual audit remains pending (0/28); root cause not established. E5 uses one Tesla T4 session, batch 1, excludes decode/I/O/load/warm-up; no energy or end-to-end camera claim. No named identity, attendance decision or deployment readiness.

## Suggested paper framing

Precision-aware temporal reliability under domain shift: an empirical study of numerical agreement, detection failures and measured computational trade-offs. Negative results are retained. Do not claim PATU superiority or speedup.

## Next

Draft the manuscript and complete the pending private visual and independent AIRC annotation review if feasible. No additional experiment is required to describe these results as a restricted empirical study; submission readiness depends on claims and target venue.
