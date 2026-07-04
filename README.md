# ForeSight — Decentralized V2V Road Hazard Warning System

> **Tata Technologies InnoVent 2027** | Track A4 — Edge AI

A swarm of vehicles that warn each other about road hazards in real time. No cloud. No cell tower. No central server. Just vehicles talking directly to each other over a local broadcast network — exactly like short-range radio.

---

## The problem it solves

Drivers discover potholes, sudden braking, and road debris on impact. By then it is too late. Current solutions either require internet connectivity (Waze, Google Maps), expensive dedicated radio hardware (DSRC, C-V2X), or only help the individual vehicle (ADAS, Mobileye). None of them work on rural roads with no signal.

ForeSight enables vehicles to share hazard data peer-to-peer. A trailing vehicle gets warned before it physically reaches a confirmed hazard — with 80+ metres of stopping distance still available.

---

## What you will see in the demo

Four vehicles drive the same road. Two real potholes, one tree shadow, one speed bump.

1. **No false alarms.** The shadow triggers the camera but no physical jolt follows — discarded silently. The speed bump causes a jolt but no camera hit — also discarded. Neither ever reaches the network.

2. **Consensus confirmation.** Pothole A stays PENDING after the first and second vehicles report it. Only when a third independent vehicle validates the same spot does it flip to CONFIRMED across every dashboard simultaneously.

3. **Warned before arrival.** CAR_04 is still 80 metres away. It never touched the pothole. Its dashboard shows `⚠ HAZARD AHEAD — 80 m — SLOW DOWN` purely from what the swarm already broadcast. This is the core result.

---

## Features implemented

| Feature | Module | Description |
|---|---|---|
| Pothole detection | `fusion.py` | Camera + IMU correlated within 250 ms window |
| Spatial hashing | `spatial.py` | GPS grid cells (~11 m), O(1) hazard lookup |
| Swarm consensus | `consensus.py` | 3-reporter threshold, PENDING to CONFIRMED |
| Driver warning | `warning.py` | Look-ahead alert up to 150 m ahead |
| Emergency routing | `emergency.py` | Ambulance tracking + lane clearance instruction |
| Collision warning | `collision.py` + `trajectory_prediction.py` | TTC-based forward collision detection |
| Blind spot detection | `blindspot.py` | Left/right blind zone monitoring from peer telemetry |
| Hard braking alert | `braking_alert.py` | Sudden deceleration broadcast to following vehicles |
| Speed alert | `speed_alert.py` | Dangerous speed differential detection |
| Alert throttling | `alert_throttling.py` | Max-heap priority queue, suppresses lower alerts during emergencies |
| Voice guidance | `voice_guidance.py` | Edge TTS with priority cooldowns |
| Driver HUD | `scripts/hud.py` | Full-screen perspective road view with countdown |

---

## Quick start

```bash
pip install -r requirements.txt
```

### Run the demo (4 vehicles)

```bash
python run_demo.py
```

Opens four independent vehicle processes. Dashboard URLs printed on launch:

| Vehicle | Dashboard |
|---|---|
| TRUCK_01 | http://localhost:8801 |
| CAR_02 | http://localhost:8802 |
| CAR_03 | http://localhost:8803 |
| CAR_04 | http://localhost:8804 |

Speed it up with `--time-factor 8` for a quick look.

### God-view monitor (for screen recording)

In a second terminal:

```bash
python monitor/monitor.py
# open http://localhost:8800
```

The monitor is a passive observer only. It never transmits and plays no part in the network.

### Driver HUD (the experience view)

```bash
python scripts/hud.py               # CAR_04 by default
python scripts/hud.py --ws-port 8801  # or any other vehicle
python scripts/hud.py --mode emergency   # emergency routing animated demo
python scripts/hud.py --mode trajectory  # trajectory/FCW animated demo
```

Full-screen perspective road with a live consensus meter (1 to 3) and distance countdown. Put this next to the god-view monitor for the best recording split. Use `--mode emergency` or `--mode trajectory` for standalone animated demos of those features.

### Headless metrics

```bash
python run_tests.py
```

```
Detection precision:      100% (2 real potholes validated, 0 false alarms broadcast)
Detection recall:         100% (2/2 real potholes detected)
False-positive rejection: 100% (shadow + speed bump both discarded)
Hazards confirmed:        2/2 via multi-vehicle consensus
Median confirm latency:   ~22000 ms from first report to CONFIRMED
Pre-arrival warnings:     2 (vehicles warned before physically reaching a hazard)
Infrastructure used:      0 servers, 0 internet, 0 cell towers
```

### Test suite

```bash
python -m unittest discover -s tests -p "test_*.py"
```

19 test modules covering protocol, fusion, consensus, spatial, transport, all detection features, alert pipeline, dashboard, and full swarm acceptance.

---

## How it works

```
sensors (camera + IMU)
    |
fusion.py          -- camera + IMU correlated within 250 ms window
    |
consensus.py       -- reporter set; PENDING -> CONFIRMED at 3 distinct reporters
    |
transport.py       -- UDP broadcast; every peer on the subnet receives
    |
received packets -> consensus.on_received() -> no re-broadcast
    |
peer map update    -- position/speed/heading for collision, blind spot, emergency
    |
status loop        -- collision, braking, speed, trajectory, warning computed every tick
    |
alert_throttling   -- 7-tier priority queue; highest alert surfaces to HUD
    |
voice_guidance     -- edge TTS with per-type cooldowns
    |
dashboard snapshot -> WebSocket -> browser (fully offline)
```

**Key design decisions:**

- **No re-broadcast.** Each node only transmits its own detections. A received packet updates local state but is never forwarded. This prevents message storms.
- **False-positive rejection by design.** A lone camera hit (shadow) and a lone IMU jolt (speed bump) are both discarded at the fusion layer before anything reaches the network.
- **Consensus requires 3 independent reporters.** A single faulty or spoofed sensor cannot confirm a hazard.
- **Every packet is signed.** HMAC-SHA256 with a pre-shared key. Invalid signatures are dropped before entering consensus.
- **Hardware-ready abstraction.** The `SensorSource` interface in `sensors.py` is the only seam between simulation and real hardware. Swap in a real MPU-6050 and camera driver here; everything above it stays unchanged.

---

## Running across multiple laptops (LAN)

```bash
# All vehicles on one machine but LAN-addressed:
python run_demo.py --lan

# Or one vehicle per laptop:
python src/main.py --vehicle TRUCK_01 --lan
python src/main.py --vehicle CAR_02 --lan
```

If your network is not a standard /24, pass the broadcast address explicitly:

```bash
python src/main.py --vehicle TRUCK_01 --broadcast-addr 192.168.1.255
```

Find your broadcast address with `ip addr` (Linux/Mac) or `ipconfig` (Windows). No other change needed.

---

## Repository structure

```
ForeSight/
├── config/
│   ├── world.json          # road geometry and feature ground truth
│   └── vehicles.json       # vehicle IDs, speeds, start offsets, dashboard ports
├── src/
│   ├── main.py             # entrypoint: launches one vehicle node
│   ├── node.py             # VehicleNode: asyncio event loop, wires all modules
│   ├── protocol.py         # unified V2V packet schema, HMAC signing, all constants
│   ├── transport.py        # UDP broadcast + in-memory test bus
│   ├── sensors.py          # SensorSource interface + simulated source
│   ├── fusion.py           # camera + IMU time-window correlation
│   ├── spatial.py          # GPS grid hashing, haversine geometry, hazard map
│   ├── consensus.py        # reporter-set consensus, TTL self-healing
│   ├── warning.py          # look-ahead driver warning
│   ├── emergency.py        # ambulance tracking, lane clearance
│   ├── collision.py        # forward collision warning, TTC
│   ├── trajectory_prediction.py  # dead-reckoning path forecast
│   ├── blindspot.py        # left/right blind zone detection
│   ├── braking_alert.py    # hard braking hazard broadcast
│   ├── speed_alert.py      # dangerous speed differential
│   ├── alert_throttling.py # max-heap priority alert queue
│   ├── voice_guidance.py   # TTS alert delivery
│   └── dashboard_server.py # per-node WebSocket server
├── web/
│   └── dashboard.html      # self-contained offline vehicle dashboard
├── monitor/
│   ├── monitor.py          # passive god-view observer
│   └── monitor.html        # all vehicles + all hazards in one frame
├── scripts/
│   └── hud.py              # full-screen driver HUD (perspective road view)
├── tests/                  # 19 test modules
├── run_demo.py             # launches full 4-vehicle scenario
└── run_tests.py            # headless acceptance run, prints metrics
```

---

## Tech stack

- **Python 3.11+**, standard library only except `websockets` (dashboard)
- **asyncio** — one event loop per vehicle node, six concurrent coroutines
- **UDP broadcast** — `SO_REUSEADDR` + `SO_BROADCAST`, port 50505 default
- **HMAC-SHA256** — packet authentication, pre-shared key
- **edge-tts** — Microsoft Neural TTS for voice alerts (optional)
- **Vanilla JS + Canvas** — fully offline dashboard, no external assets

---

## Requirements

Python 3.11 or higher. On Windows use `python`; on Linux/Mac use `python3`.

```
websockets
edge-tts
```

Install with `pip install -r requirements.txt`.
