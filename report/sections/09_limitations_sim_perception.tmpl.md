# 9.x Limitations: simulator and perception

*Owner: Shubham Kulkarni.*

**The world is flat.**
- The ground is a single orthophoto plane, and geotagging assumes flat ground (`geotag_method = "flat"`).
- Real terrain with relief adds error that grows with slope and height above the takeoff point. None of
  that error is in our simulation numbers.
- Buildings and trees are part of the photo, so they do not lean in an off-nadir view and cannot hide
  a person. A pasted person in the simulator is never under canopy. In HERIDAL, some people are.
- Obstacles exist only as no-fly cells. Nothing collides physically.

**Simulated people come from the same dataset as the detector's training data.** The pasted people are
cut from HERIDAL photos the detector never trained, validated or tested on. They are still the same kind
of people, clothes, cameras and season. In-simulation detection and geotag numbers are therefore likely
better than what a truly new domain would give. This is one reason our real-world claim rests on the
official HERIDAL test split (8.x.1) and not on simulation.

**Compositing is approximate.**
- Pasted people are matched to the scene for colour, blur and noise, and get a synthetic shadow from one
  sun direction.
- Lighting direction and camera response still differ between the Croatian HERIDAL photos and the New
  Zealand LINZ photos.
- The native ground resolution of HERIDAL crops is not published per image. We assume 2.2 cm/px
  [UNCERTAIN] and resample to the scene's resolution. A wrong value would make pasted people slightly
  too large or too small. Person length is drawn from 1.5–1.85 m and distractor length from 1.0–1.4 m.
- The shortcut test (8.x.3) is evidence that the detector does not key on the blending. It does not
  prove the composite is realistic.

**The detector is weaker on simulated frames than on real photos** (8.x.2). Simulated people are
smaller in pixels than in the training data and sit on softer ground. A share of victims, mostly people
in muted clothing, is never detected in a single look. This caps the victim recall any coordinator can
reach with one pass. We chose not to drop hard-to-detect crops, because that would inflate every
simulation result.

**Distractors are simple.** Distractors are compact objects cut from HERIDAL backgrounds: shrubs, rocks,
debris, fabric and gear. They are found automatically as blobs that stand out from their surroundings.
They are not a model of the specific confusers in a flood, such as livestock, floating objects or people
on roofs. HERIDAL does not label every person, so a few distractor crops may contain an unlabelled
person; we did not check all of them by hand.

**Flight and sensing models are simple.**
- Each drone is a kinematic point mass with first-order velocity tracking, acceleration and speed
  limits, and Ornstein–Uhlenbeck wind. There are no rotor dynamics, battery model or downwash.
- Attitude is derived from commanded acceleration, so the camera tilts the way a real multirotor does
  when it accelerates, but without attitude-controller transients.
- GNSS error is a first-order Gauss–Markov process with consumer-grade parameters. Multipath,
  satellite-geometry changes and RTK are not modelled.

**Radio model.** Packet loss is Bernoulli or Gilbert–Elliott per link, with a hard range cutoff, delay
plus jitter, and scheduled coordinator blackouts. There is no interference between drones, no bandwidth
limit and no terrain shadowing.

**Fast mode is a model of the detector, not the detector.** Falsification runs use a detection sensor
model measured from the real detector on tuning runs. It treats each frame's detection of each object as
independent given visibility. The real detector's misses are correlated: a hard-to-see person stays hard
to see. Fast mode may therefore understate how often a person is missed on every look. Perception
results in this report come only from rendered frames and the real detector.

**Compute.** The rendered-frames mode runs the detector on a GPU. On the CPU-only 4-core machine of
T-SIM-1, missions run in fast mode or with frames but no detector. The rendered + detector timing for
T-SIM-4 was measured on our GPU workstation ({{sim:frames_matrix.cpu_count}} CPU threads, 1 GPU).
