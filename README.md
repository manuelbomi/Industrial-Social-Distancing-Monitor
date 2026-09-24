# Industrial Social Distancing Monitor (YOLOv3 + Edge AI)

Real-time computer-vision system that detects when 2 or more people violate
a configurable minimum distance (default: 6 ft / 1.8 m) in a workspace,
using YOLOv3 person detection and a **ground-truth, tape-measured
homography** for accurate real-world distance -- not a rough pixel-distance
guess. On violation, it sounds an on-device buzzer, saves an annotated
snapshot, and emails/SMS-alerts the location and image to whoever is
responsible for the zone. The same codebase runs unmodified on Raspberry Pi,
NVIDIA Jetson (Nano through AGX Orin), and any generic USB-camera Linux box,
so you can benchmark real hardware before committing to a fleet-wide SKU.

> Originally built and field-tested during the COVID-19 pandemic on
> Raspberry Pi and multiple Jetson boards side-by-side to compare
> performance; see `Covid 19 Social Distancing using YOLO v3.avi` in this
> repo for the original demo recording.



#### Video of a beta version of this project is available on the project's Google Drive here:
https://drive.google.com/file/d/1BPpeSBEaW_udq0PmJhfh6bF2m9AIG0KV/view

## Table of contents

1. [System architecture](#system-architecture)
2. [How it works](#how-it-works)
3. [Repository layout](#repository-layout)
4. [Hardware architecture decision guide](#hardware-architecture-decision-guide)
5. [Quick start (development)](#quick-start-development)
6. [Production deployment guide (industrial environment)](#production-deployment-guide-industrial-environment)
7. [Privacy, compliance & ethical considerations](#privacy-compliance--ethical-considerations)
8. [Troubleshooting](#troubleshooting)
9. [Other applications for this architecture](#other-applications-for-this-architecture)
10. [Roadmap / suggested extensions](#roadmap--suggested-extensions)

---

## System architecture

```mermaid
flowchart LR
    subgraph Edge["Edge device (Raspberry Pi / Jetson / x86)"]
        CAM["Camera\n(USB / Pi CSI / Jetson CSI)"] --> DET["YOLOv3 person detector\n(OpenCV DNN, detection/yolo_detector.py)"]
        DET --> HOMO["Ground-plane homography\n(detection/distance.py)"]
        HOMO --> RULE{"2+ people\ncloser than 1.8 m?"}
        RULE -->|"yes"| BUZ["GPIO buzzer / siren\n(alerts/buzzer.py)"]
        RULE -->|"yes"| SNAP["Save annotated snapshot"]
        RULE -->|"no"| OVER["Overlay + local display\n(if not headless)"]
        SNAP --> NOTIFY["Email / SMS notifier\n(alerts/notifier.py)"]
        BUZ --> OVER
        NOTIFY --> OVER
    end
    NOTIFY -->|"SMTP"| MAIL[("Security / facility\nmanagement inbox & phone")]
```

**Request/response flow for a single frame:**

```mermaid
sequenceDiagram
    participant Cam as Camera
    participant Main as main.py loop
    participant Det as PersonDetector
    participant Dist as GroundPlaneCalibration
    participant Buz as Buzzer (GPIO)
    participant Not as ViolationNotifier

    Cam->>Main: frame (BGR)
    Main->>Det: detect(frame)
    Det-->>Main: persons [box, confidence, foot_point]
    Main->>Dist: distance_m(foot_a, foot_b) for every pair
    Dist-->>Main: distances in meters
    alt 2+ people closer than 1.8 m
        Main->>Buz: on()
        Main->>Main: cv2.imwrite(snapshot)
        Main->>Not: notify(count, snapshot)
        Not-->>Main: sent, or skipped (cooldown/no creds)
    else no violation
        Main->>Buz: off()
    end
    Main->>Main: draw overlay, display/save frame
```

---

## How it works

### 1. Person detection -- YOLOv3 via OpenCV DNN

`detection/yolo_detector.py` loads a Darknet YOLOv3 (or YOLOv3-tiny) model
through `cv2.dnn`, filters detections to COCO class 0 (`person`) only, and
runs Non-Max Suppression to collapse duplicate boxes. OpenCV's DNN module
was chosen specifically because it runs on **plain CPU** (Raspberry Pi) and
transparently switches to **CUDA** (Jetson) with one config flag, using the
exact same Python code and model files on every board -- the portability
this project needs to let you A/B test hardware fairly. The trade-off is
raw speed: a hand-built TensorRT engine on Jetson will out-perform
`cv2.dnn`'s CUDA backend by a meaningful margin (see the [hardware
guide](#hardware-architecture-decision-guide)).

### 2. Ground-plane distance -- why not just measure pixels?

A camera image is a *perspective* projection: two people 1.8 m apart near
the bottom of the frame (close to the camera) are far apart in pixels; the
same 1.8 m gap near the top of the frame (far from the camera) is only a
few pixels. A fixed pixel-distance threshold is therefore only correct at
one specific distance from the camera and wrong everywhere else -- not
acceptable for a safety system.

The fix is a **planar homography**: a 3x3 matrix, computed once per camera
from 4 measured ground-truth points, that maps any pixel on the floor to
its true real-world position in meters.

![Ground-plane homography diagram](docs/images/homography_diagram.svg)

`calibration/calibrate.py` is the tool that produces this: you place 4
markers on the floor, measure their real positions with a tape measure, and
click the same 4 points in a captured frame. `detection/distance.py` then
projects every detected person's **foot point** (bottom-center of their
bounding box -- the point that actually touches the floor) through the
homography and computes ordinary Euclidean distance in real meters. This is
the same technique used in sports-analytics "player tracking on a top-down
pitch" systems and is standard practice for this class of problem, not a
one-off hack.

### 3. Violation logic

`detection/distance.py`'s `find_violations()` checks every pair of detected
people (an O(n²) all-pairs comparison -- perfectly fine since a camera
rarely sees more than a few dozen people at once) and returns everyone
involved in at least one pair closer than `MIN_SAFE_DISTANCE_M` (1.8 m by
default). `main.py` only escalates (buzzer + alert) once at least
`VIOLATION_GROUP_SIZE` (2 by default) people are implicated, so a site can
raise this if it wants to tolerate brief two-person passes and only
escalate on larger clusters.

### 4. Alerting -- buzzer, email, SMS

- **Buzzer** (`alerts/buzzer.py`): auto-detects `Jetson.GPIO` or
  `RPi.GPIO` and drives a GPIO pin; falls back to a console-logged
  simulation on any other host so the whole pipeline is developable on a
  laptop with no GPIO hardware at all. See the wiring diagram in the
  [deployment guide](#electrical--buzzersiren-wiring) -- **do not** wire an
  industrial siren directly to a GPIO pin.
- **Email / SMS** (`alerts/notifier.py`): sends the annotated snapshot plus
  device ID, location, and timestamp over SMTP. SMS is sent as a side
  effect of email, via each US carrier's free email-to-SMS gateway address
  (e.g. `5551234567@vtext.com`) -- zero third-party SMS accounts or
  per-message cost, at the trade-off of best-effort (unauthenticated,
  sometimes rate-limited by carriers) delivery. A cooldown
  (`ALERT_COOLDOWN_SECONDS`) stops a sustained violation from flooding
  recipients.

---

## Repository layout

```
config.py                    # every tunable parameter, overridable via .env
main.py                      # real-time detection loop (the entry point)
benchmark.py                 # cross-device FPS benchmark
download_models.py           # fetches YOLOv3 cfg/weights/names
requirements.txt
.env.example                 # copy to .env and fill in
.gitignore

detection/
  yolo_detector.py           # YOLOv3 person detection (OpenCV DNN)
  distance.py                # homography calibration + pairwise distance

camera/
  capture.py                 # USB / Raspberry Pi CSI / Jetson CSI camera abstraction

alerts/
  buzzer.py                  # GPIO buzzer (Jetson.GPIO / RPi.GPIO / simulated)
  notifier.py                # email + SMS-via-email alerting

calibration/
  calibrate.py                # interactive ground-plane calibration tool
  calibration.json           # generated per camera, gitignored (site-specific)

systemd/
  social-distancing-monitor.service   # unattended, auto-restarting production service

docs/images/                 # diagrams used in this README
models/                      # YOLOv3 cfg/weights/names -- fetched, not committed
snapshots/                   # violation snapshots -- runtime output, gitignored
```

---

## Hardware architecture decision guide

This is the question every AI/vision architect actually has to answer
before writing a purchase order: **which board, at what quantity, for what
accuracy/throughput, at what total cost of ownership?** This project was
originally built to answer exactly that by running the identical detection
code on Raspberry Pi and several Jetson boards side by side
(`benchmark.py` exists for precisely this reason -- run it on your actual
candidate hardware before committing, since published third-party
benchmarks rarely match your exact model variant, resolution, and
confidence threshold).

### Dimensions that actually drive the decision

| Dimension | Why it matters here |
|---|---|
| **Throughput vs. accuracy** | YOLOv3-tiny buys 3-4x the FPS of full YOLOv3 at a real accuracy cost, especially on small/distant/partially-occluded people -- a bigger issue in a cluttered industrial scene than in a clean demo video. |
| **Framework path** | `cv2.dnn` (this repo) is portable but leaves performance on the table vs. a vendor-optimized runtime (TensorRT on Jetson, the Edge TPU compiler on Coral). Moving to the optimized path is extra engineering effort and, for Coral, a real architectural change (INT8 quantization, and YOLO's `route`/`upsample`/`shortcut` layers are only partially supported by the Edge TPU compiler, so a straight port often falls back to the CPU for part of the graph). |
| **Power & thermal budget** | Determines whether you need a fanless sealed enclosure (factory dust/washdown environments favor low-power, passively-cooled boards) or can accept a fan and vents. |
| **Cost per node x number of nodes** | A $30/node difference is noise at 3 pilot cameras and a board-selection-defining number at 300 cameras across a facility. |
| **Multi-stream scalability** | One board per camera (distributed edge) vs. one beefier board/server aggregating several camera streams (centralized edge) is a topology decision, not just a hardware spec -- see the flowchart below. |
| **Longevity / vendor roadmap risk** | Industrial deployments run 3-7+ years. A board that's discontinued mid-rollout is a real project risk -- always check the vendor's current lifecycle/EOL notices before locking in a SKU for a large rollout. |
| **Ecosystem & team skill fit** | CUDA/TensorRT, TFLite/Edge TPU, and plain OpenCV-CPU are three different skill sets and debugging experiences; picking the one your team can actually support in production matters as much as raw FLOPS. |

### Comparison table (indicative -- always confirm with `benchmark.py` on your exact hardware/model/resolution before committing)

| Device | Compute | Typical power | Approx. unit cost (USD) | Full YOLOv3 @ 416 (indicative FPS) | YOLOv3-tiny @ 416 (indicative FPS) | Multi-camera per node | Longevity / ecosystem notes |
|---|---|---|---|---|---|---|---|
| **Raspberry Pi 4/5** (CPU only) | Quad-core Arm Cortex-A72/A76, no accelerator | ~4-7 W | $35-75 | ~0.3-0.8 (impractical) | ~1.5-3 | No -- single stream already saturates the CPU | Excellent for a large fleet: cheap, huge community, and Raspberry Pi Ltd has publicly committed to long industrial availability for the Compute Module line -- confirm current EOL dates before a multi-year rollout regardless. |
| **Raspberry Pi + Google Coral USB Accelerator** | Edge TPU (INT8 only) + Pi host CPU | ~+2 W over Pi alone | +$60-75 add-on | N/A (requires TFLite conversion) | Model-dependent; well-mapped lightweight detectors can hit ~10-25 FPS at lower resolution, but YOLO's route/upsample layers often partially fall back to CPU, eroding the gain | No | Real speed requires re-architecting the pipeline (TFLite + Edge TPU compiler, likely a different, TPU-friendly detector rather than a straight YOLOv3 port). Google's long-term hardware investment in the Coral line has been inconsistent -- treat as a procurement/roadmap risk for a large multi-year rollout. |
| **Google Coral Dev Board** | On-board Edge TPU + NXP i.MX8M | ~2-5 W | ~$130-170 (availability has been inconsistent) | Same caveats as above | Same caveats as above | No | Smaller community/tooling ecosystem than Raspberry Pi OS or JetPack; same vendor-roadmap caveat as the USB Accelerator. |
| **NVIDIA Jetson Nano** | 128-core Maxwell GPU + quad Cortex-A57 | ~5-10 W | historically ~$150 (module) | ~2-4 (`cv2.dnn` CUDA) | ~10-16 (`cv2.dnn` CUDA) | Limited (1, maybe 2 low-res streams) | NVIDIA has been sunsetting the original Nano/TX2 generation in favor of the Orin family -- do not design a new multi-year rollout around it without checking current NVIDIA lifecycle notices. A hand-built TensorRT FP16 engine (not what this repo uses by default) is notably faster than the `cv2.dnn` path shown here. |
| **NVIDIA Jetson Xavier NX** | 384-core Volta GPU + Tensor Cores + DLA, 6-core Carmel | ~10-20 W (configurable) | ~$400-500 (module) | ~8-15 (`cv2.dnn` CUDA); notably higher with a TensorRT FP16 engine | ~30-45 | Yes -- 2-4 modest-resolution streams, especially offloading some work to the DLA | Mature CUDA/TensorRT tooling; strong choice when you need real accuracy headroom (full model, not just tiny) at moderate power. |
| **NVIDIA Jetson Orin Nano** | Ampere GPU, up to ~40-67 TOPS depending on SKU | ~7-15 W | from ~$249 | Comfortably real-time with `cv2.dnn` CUDA; large additional headroom with TensorRT | Well above real-time | Yes, single high-res stream with room to spare | NVIDIA's current recommended entry point -- the natural successor to the original Nano for new designs. |
| **NVIDIA Jetson Orin NX** | Ampere GPU, up to ~100 TOPS | ~10-25 W | ~$399-699 | Comfortably real-time, multiple streams | Well above real-time | Yes -- several streams per node | Good fit for a "few cameras per node" aggregation topology instead of one board per camera. |
| **NVIDIA Jetson AGX Orin** | Ampere GPU, up to ~275 TOPS (top SKU) | ~15-60 W | $1,999+ | Real-time with large multi-stream headroom | Massive headroom -- room to run a heavier/more-accurate model than YOLOv3 entirely | Yes -- designed for many simultaneous RTSP streams | Best fit as a **zone/facility aggregation node** rather than a per-camera edge device; also the right platform if you plan to upgrade past YOLOv3 (e.g. to YOLOv8/v9 or a transformer detector) later. |
| **x86 mini-PC / industrial PC + discrete or embedded GPU** | Full CUDA/TensorRT or OpenVINO stack, no ARM cross-compilation | 50-150+ W | $800-3,000+ (GPU-dependent) | High, with large multi-stream headroom | Very high | Yes -- a single server-class box can aggregate many camera RTSP feeds | Best when a site already has server-room space/power and prefers centralizing compute over distributing it; downside is every camera needs a network run back to that room, and it becomes a single point of failure for every zone it serves. |

*(Intel's Neural Compute Stick 2 / OpenVINO path is a further alternative to Coral for Intel-centric teams; Intel has since folded most of that story into OpenVINO support for integrated GPUs/NPUs on current-generation Intel CPUs rather than the standalone NCS2 stick -- worth a look if your team already has Intel tooling expertise.)*

### Picking a topology, not just a board

```mermaid
flowchart TD
    Start["Choose edge hardware"] --> Q1{"Power / enclosure budget?"}
    Q1 -->|"< 5W, battery/PoE, fanless"| RPiOnly["Raspberry Pi + YOLOv3-tiny (CPU only)"]
    Q1 -->|"5-15W"| Q2{"Need full-model accuracy per camera?"}
    Q2 -->|"No, cost-sensitive, high volume"| Coral["RPi + Coral accelerator (requires TFLite re-engineering)"]
    Q2 -->|"Yes"| JetsonEntry["Jetson Orin Nano"]
    Q1 -->|"15-60W"| Q3{"One camera per node, or aggregating several?"}
    Q3 -->|"Single camera, high accuracy"| JetsonMid["Jetson Orin NX / Xavier NX"]
    Q3 -->|"Multiple cameras per node"| JetsonHigh["Jetson AGX Orin"]
    Q1 -->|"> 60W, server room available"| X86["x86 edge server + GPU aggregating many RTSP streams"]
```

### Practical recommendation

- **Pilot / proof-of-value, 1-5 cameras, cost-sensitive:** Raspberry Pi 4 +
  YOLOv3-tiny (`USE_TINY_MODEL=1`, `USE_CUDA=0`). Cheapest way to validate
  the concept on-site; accept lower accuracy/FPS as the trade-off.
- **Single-camera production node needing full-model accuracy:** Jetson
  Orin Nano/NX. Best accuracy-per-watt-per-dollar today for a per-camera
  edge node, and NVIDIA's current recommended platform (better longevity
  story than the original Nano).
- **Multi-camera zone or facility aggregation:** Jetson AGX Orin, or an x86
  edge server with a GPU if you already have server-room infrastructure and
  prefer centralizing compute over a device-per-camera fleet.
- **Very large fleets (hundreds of cameras) where per-unit cost dominates:**
  Model the Raspberry Pi + Coral path carefully -- the *hardware* cost is
  attractive, but budget real engineering time for TFLite conversion and
  validate that your specific detector maps cleanly onto the Edge TPU
  before committing at scale; the tooling/ecosystem risk is the real cost
  here, not the board price.

---

## Quick start (development)

```bash
pip install -r requirements.txt
python download_models.py --tiny        # or omit --tiny for full yolov3
cp .env.example .env                     # then edit .env
python calibration/calibrate.py --source 0
python main.py
```

Press `q` in the display window to quit (development/non-headless only).

---

## Production deployment guide (industrial environment)

### Bill of materials (per camera node)

- Edge compute board (see [hardware guide](#hardware-architecture-decision-guide) above)
- Camera: USB/UVC webcam, Raspberry Pi CSI module, or Jetson-compatible CSI module
- Buzzer or siren + driver transistor/relay (see wiring below)
- Fanless/sealed enclosure rated for the site's dust/moisture/temperature conditions
- PoE splitter or local 5V/12V power supply, sized for board + accelerator + siren
- Network drop (Ethernet preferred over Wi-Fi for alert reliability) or an approved industrial Wi-Fi bridge

### Camera placement & field-of-view planning

- Mount high enough and angled to see the full floor area you need to
  monitor, minimizing occlusion from shelving, machinery, or pallets.
- Avoid extreme wide-angle/fisheye lenses if possible -- the homography
  calibration assumes a reasonably well-behaved (low-distortion)
  perspective projection; heavy lens distortion should be corrected (e.g.
  with `cv2.undistort` and a one-time lens calibration) before this
  project's homography step for best accuracy.
- Ensure adequate, consistent lighting -- YOLOv3 accuracy drops in low
  light or under strong backlighting from windows/skylights.

### Ground-plane calibration procedure

1. Tape out 4 reference points on the floor in the camera's field of view
   (a rectangle is easiest to measure but not required).
2. Measure each point's real-world (x, y) position in meters with a tape
   measure, relative to one fixed origin.
3. Run `python calibration/calibrate.py --source 0`, click the same 4
   points in the image in the same order you measured them, then enter
   each point's measured (x, y) when prompted.
4. Re-run this any time the camera is physically moved, re-aimed, or
   refocused -- the resulting `calibration.json` is only valid for the
   exact camera pose it was generated from.
5. Sanity-check: have two people stand exactly 1.8 m apart (tape measure)
   in different parts of the frame (near and far from the camera) and
   confirm `main.py`'s on-screen distance label reads ~1.8 m in both
   positions before going live.

### Electrical: buzzer/siren wiring

![Buzzer wiring diagram](docs/images/buzzer_wiring.svg)

GPIO pins source only a few milliamps at 3.3V -- enough for a small active
buzzer module with its own onboard driver, but never enough (or the right
voltage) for a panel-mount industrial siren. Drive the GPIO into an NPN
transistor (or an opto-isolated relay module for a 12V/24V siren) that
switches the siren's own supply instead, as shown above. Include a flyback
diode across any relay coil.

### Software installation on the device

```bash
sudo apt update && sudo apt install -y python3-pip python3-venv
git clone <your-repo-url> Covid_19_social_distancing_solution
cd Covid_19_social_distancing_solution
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_models.py --tiny   # match the choice you made in the hardware guide
```

On Jetson, also confirm OpenCV was built with CUDA support if you intend
`USE_CUDA=1` (JetPack's preinstalled OpenCV normally has this; a pip-installed
`opencv-python` does **not**). On Raspberry Pi, install `RPi.GPIO` and
`picamera2` from `apt` (already preinstalled on current Raspberry Pi OS
images) rather than pip.

### Environment configuration

```bash
cp .env.example .env
```

Fill in, per device: `DEVICE_ID`, `LOCATION_NAME`, `CAMERA_SOURCE`,
`BUZZER_PIN`, `SMTP_*` / `ALERT_EMAIL_TO` / `ALERT_SMS_TO`, and
`USE_TINY_MODEL`/`USE_CUDA` matching the hardware decision you made above.
**Set `HEADLESS=1`** -- a production edge box has no attached display, and
`cv2.imshow()` will error or hang without this flag.

For Gmail SMTP, `SMTP_PASSWORD` must be a 16-character **App Password**
(myaccount.google.com/apppasswords), not your normal account password.

Common US carrier email-to-SMS gateways for `ALERT_SMS_TO`:

| Carrier | Gateway domain |
|---|---|
| Verizon | `number@vtext.com` |
| AT&T | `number@txt.att.net` |
| T-Mobile | `number@tmomail.net` |
| Sprint | `number@messaging.sprintpcs.com` |

### Running as an unattended, auto-restarting service

```bash
sudo cp systemd/social-distancing-monitor.service /etc/systemd/system/
# edit the User=, WorkingDirectory=, and paths in that file first
sudo systemctl daemon-reload
sudo systemctl enable --now social-distancing-monitor
journalctl -u social-distancing-monitor -f      # live logs
```

The unit sets `Restart=on-failure`, so a camera disconnect or unhandled
exception restarts the service automatically after 5 seconds rather than
leaving a zone unmonitored until someone notices.

### Network topology for a multi-camera site

```mermaid
flowchart LR
    subgraph "Zone A"
        CamA["Edge device A"]
    end
    subgraph "Zone B"
        CamB["Edge device B"]
    end
    subgraph "Zone C"
        CamC["Edge device C"]
    end
    CamA -->|"SMTP alert"| Mail[("Mail relay / server")]
    CamB -->|"SMTP alert"| Mail
    CamC -->|"SMTP alert"| Mail
    Mail --> Security["Security team email / SMS"]
    Mail --> Mgmt["Facility management inbox"]
    CamA -.->|"optional extension, not built-in:\ncentral metrics/log shipping"| Central["Grafana / Prometheus / MQTT broker"]
    CamB -.-> Central
    CamC -.-> Central
```

Each device alerts independently over SMTP by design -- there is no single
central server required for the core safety function to work, which means
one device's failure or network drop cannot silently take down alerting for
other zones. If you want a facility-wide live dashboard, add a lightweight
MQTT publish of each frame's violation count/FPS (not included by default;
see [Roadmap](#roadmap--suggested-extensions)).

### Go-live checklist

- [ ] Calibration sanity-checked with a real 1.8 m tape-measure test in
      both near and far parts of the frame
- [ ] `HEADLESS=1` set, service starts clean on boot (`sudo reboot` and
      confirm with `systemctl status`)
- [ ] Buzzer physically tested (force a violation, confirm audible alarm)
- [ ] Test alert email/SMS actually received by the real on-call recipient
- [ ] `ALERT_COOLDOWN_SECONDS` reviewed with the site's security team
      (too short = alert fatigue, too long = slow escalation)
- [ ] Snapshot directory has a cleanup/rotation plan (small SD cards fill
      up fast under continuous operation)
- [ ] Privacy notices posted per your [compliance review](#privacy-compliance--ethical-considerations)
- [ ] `benchmark.py` run on-site to confirm real achieved FPS at the actual
      deployed resolution/lighting, not just lab conditions

---

## Privacy, compliance & ethical considerations

This system processes live video of people in a workspace. Before
deploying:

- **Notice**: post clear signage that video analytics are in use in the
  monitored area, per your local/regional workplace privacy requirements.
- **Data minimization**: this project does not perform facial recognition
  or identity tracking -- it only detects generic "person" boxes and
  measures distance. Avoid adding identity-linking features unless there is
  a specific, lawful, and disclosed purpose for doing so.
- **Retention**: snapshots in `snapshots/` are a local audit trail, not a
  surveillance archive by design -- define and enforce a retention/deletion
  policy appropriate to your jurisdiction and company policy rather than
  keeping them indefinitely.
- **Access control**: restrict who can view snapshots and alert emails to
  the people with a legitimate safety responsibility for that zone.
- **Legal review**: workplace video monitoring and employee-facing safety
  alerting are regulated differently across jurisdictions (works councils,
  union agreements, and regional privacy law can all apply) -- have this
  reviewed by your legal/HR function before go-live, not just IT/engineering.

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `cv2.error` on `readNetFromDarknet` | `models/` is missing files -- run `download_models.py` (with/without `--tiny` matching `USE_TINY_MODEL`). |
| Very low FPS on Raspberry Pi | Full YOLOv3 on CPU-only hardware is not real-time; set `USE_TINY_MODEL=1`, and confirm `USE_CUDA=0`. |
| `cv2.imshow` hangs or errors | You're running headless (SSH, systemd service) without `HEADLESS=1` set. |
| Distances look wrong / violations never trigger | Re-run calibration; confirm you clicked points in the same order you measured them, and sanity-check with a real 1.8 m tape-measure test. |
| Buzzer never sounds, but console prints "(simulated)" | Neither `Jetson.GPIO` nor `RPi.GPIO` is importable -- install the one matching your board (from `apt`/vendor image, not pip), and confirm you're running as a user with GPIO permissions. |
| No email/SMS received | Check `EMAIL_ENABLED=1`, verify SMTP credentials (Gmail needs an App Password, not your login password), check spam folder, confirm the carrier gateway address format for SMS. |
| `USE_CUDA=1` has no effect / same speed as CPU | Your OpenCV build likely lacks CUDA support -- pip's `opencv-python` does not include it; use JetPack's preinstalled OpenCV on Jetson, or build OpenCV with CUDA yourself. |

---

## Other applications for this architecture

The detection -> ground-plane distance -> rule -> alert pipeline built here
generalizes well beyond COVID-era social distancing. Swapping only the
"rule" stage (and sometimes the detected class) adapts it to:

- **Forklift / pedestrian proximity detection** in warehouses -- detect
  forklifts and people as separate classes and alert when a person enters
  a moving forklift's exclusion radius.
- **Restricted-zone / perimeter intrusion detection** -- replace
  "distance between two people" with "distance from a person to a
  polygonal exclusion zone" around hazardous machinery, energized
  equipment, or a construction fall-protection boundary.
- **Retail/venue occupancy & queue-length management** -- count people
  in a zone against a configured capacity limit instead of a pairwise
  distance rule.
- **Construction site safety** -- combine with a PPE classifier (hard hat /
  hi-vis vest detection) alongside the same proximity logic for
  heavy-equipment exclusion zones.
- **Livestock spacing / animal welfare monitoring** on farms -- same
  homography technique, different detector class.
- **Crosswalk / loading-dock near-miss detection** -- measure real-world
  distance and closing speed between a vehicle and a pedestrian instead of
  person-to-person.
- **General crowd-density analytics** for post-pandemic building
  management -- aggregate violation/occupancy counts over time instead of
  alerting on every instance, feeding a facility dashboard.
- **Sports/training analytics** -- the same top-down homography approach
  used here is the standard technique for mapping player positions onto a
  pitch/court from a single fixed camera.

In every case, the reusable core is `detection/distance.py`'s
`GroundPlaneCalibration` (any single fixed camera + a one-time tape-measure
calibration -> accurate real-world distances) and the
detect-decide-alert loop shape in `main.py` -- only the detector's target
class and the violation rule typically need to change.

---

## Roadmap / suggested extensions

- Central metrics/log shipping (MQTT or Prometheus exporter) for a
  facility-wide live dashboard across many devices.
- TensorRT-optimized inference path for Jetson boards, as a faster
  alternative to the portable `cv2.dnn` CUDA backend used here.
- Lens-distortion correction (`cv2.undistort`) as a pre-step for
  wide-angle/fisheye cameras, ahead of the homography calibration.
- Multi-camera handoff (tracking the same person across adjacent camera
  fields of view) for large open floor plans.
- Upgrade path to a newer detector (YOLOv8/v9, RT-DETR) on higher-TOPS
  Jetson SKUs, once accuracy/throughput needs outgrow YOLOv3.


Video of a beta version of this project is available on the project's Google Drive here:
https://drive.google.com/file/d/1BPpeSBEaW_udq0PmJhfh6bF2m9AIG0KV/view

---

## License

MIT

---


### Thank you for reading

#### Please consider giving a star if you find the repo useful. Thank you.

---

### **AUTHOR'S BACKGROUND**
### Author's Name:  Emmanuel Oyekanlu
```
Skillset:   I have experience spanning several years in data science, enterprise AI architecture and solutions, developing scalable enterprise data pipelines,
enterprise solution architecture, architecting enterprise systems data and AI applications,
software and AI solution design and deployments, data engineering, industrial intelligent vision systems, high performance computing (GPU, CUDA), machine learning,
NLP, Agentic-AI and LLM applications as well as deploying scalable solutions (apps) on-prem and in the cloud.

I can be reached through: manuelbomi@yahoo.com

Publications:  https://scholar.google.com/citations?user=S-jTMfkAAAAJ&hl=en
LinkedIn:  https://www.linkedin.com/in/emmanuel-oyekanlu-6ba98616
Github:  https://github.com/manuelbomi
Website: https://www.emmanueloyekanlu.com/

```
[![Icons](https://skillicons.dev/icons?i=aws,azure,gcp,scala,mongodb,redis,cassandra,kafka,anaconda,matlab,nodejs,django,py,c,anaconda,git,github,mysql,docker,kubernetes&theme=dark)](https://skillicons.dev)



