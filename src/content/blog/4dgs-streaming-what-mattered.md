---
title: 'Making 4D Gaussian Splatting stream: what actually mattered'
description: 'A flipbook of per-frame 3D scenes, a bit budget per attribute, and a list of things that did not work.'
pubDate: 'Dec 23 2026'
draft: true
---

> **Draft for feedback.** Numbers come from my own experiment notes; claims are limited to what I measured.

## The goal

Turn ordinary multi-camera video into a **navigable 3D scene that plays like a video**: you orbit the person while they move, in a browser or on a Quest headset. Not a rendered video: real Gaussians, decoded on the fly.

## The idea: a flipbook

Every instant is an independent 3D scene (a *flipbook*). There is no per-clip training, so any new clip goes through the same pipeline. The price is size: playing a full scene per frame is far too heavy to stream.

## Where the bits went

Compression came from choosing how many bits each attribute gets inside the SOG container (position/rotation/scale/colour/SH), not from a clever new codec:

- **344 KB per frame** with 60,000 Gaussians, which is **66 Mbps at 24 fps**.
- A custom codec, contribution-based selection, shared layers, persistent IDs and deltas **did not work** when each frame is reconstructed independently: the reconstructions are not temporally consistent, so deltas have nothing stable to refer to.

## What I got wrong first

- **"Bad stitching" was not the model.** The ghosted faces and hands depended on the *angle between neighbouring cameras*: clean at about 22°, double at about 46°, strong at about 90°. A practical rule: keep neighbours within roughly 25°. In my 4-camera fisheye rig it came down to FOV and calibration of one camera.
- **More resolution made it worse.** Going from 1120×840 to 2240×1680 lowered face quality (26.0 → 24.6 dB with 250k Gaussians).
- **Pruning to save weight** made results worse. I measured it and dropped it.
- **Memory is predictable.** Peak GPU memory with 21 cameras followed a straight line: 7.9 GiB + 0.99 GiB per megapixel of input, which tells you what fits on each machine.

## The player

A three.js + Spark player decodes chunks as they arrive, so you do not download the whole clip first. Mixed-reality mode on Quest moves and scales the virtual camera rig instead of touching millions of Gaussians.

## Limits

Short clips, a single subject, small samples, no independent quality metric yet, and no network measurements. This is an engineering log, not a paper.

## Next

The .sogd base+delta format, running a full 4D reconstruction on a 12 GB laptop GPU, and the negative results from weight-space editing of Zip-NeRF.
