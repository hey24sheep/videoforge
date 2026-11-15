---
name: thermal-limit-80c
description: "owner rule - CPU, GPU and RAM temperatures must never cross 80 C during any job"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6c6e0b2f-a2cd-4326-bbf8-c5f262050ea1
  modified: 2026-11-14T08:33:39.950Z
---

Owner (2026-11-14): system temperature of CPU, GPU or RAM must not cross 80 °C; never peak the system; must be safe in a 45 °C Delhi room, with failsafes.

**Why:** protect the laptop (RTX 4060 Laptop, Ryzen 9 8945H) during long AI/render jobs.

**How to apply:** start every long job through `tools/jobwatch.py run`: vf/thermal.py caps it (half the cores, below-normal
priority), starts it cool, throttles from 72, pauses at 80 (resume 70), kills at 88 / 20 min over 80, pauses when blind.
CPU = ACPI zone + 8 C margin. `vf thermal` reads the sensors. Limits: CPU = ACPI zone (reads
lower than the cores under load), no RAM sensor unless LibreHardwareMonitor's web server runs (needs admin + its driver:
owner's call to install). Never run heavy GPU work outside jobwatch. Related: [[long-process-watchdog]].

2026-11-14 update: owner can't run admin tools (LibreHardwareMonitor rejected for that). The CPU die temperature comes
from the AMD Radeon driver (atiadlxx.dll PMLog index 32, no admin; vf/thermal.py _amd_cpu). The ACPI zone reads 10-17 C
above it under load; it is now a separate `zone` sensor without the +8 margin (VF_TEMP_ZONE=limit|watch).


2026-11-15 owner: "use the current without acpi" -> VF_TEMP_ZONE default watch: ACPI zone ignored, AMD die sensor guards the CPU. ACPI+8 still used only when the AMD sensor is unreadable.
2026-11-15 later, owner: "You can use LIMIT" -> VF_TEMP_ZONE back to limit (zone pauses/kills too). This is the standing choice.
