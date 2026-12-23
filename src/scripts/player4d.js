// A tiny 4D Gaussian player.
// The figure is procedural (no capture data): surfaces are sampled into anisotropic Gaussians,
// skinned to a small skeleton, depth-sorted on the CPU and projected in the vertex shader.

export const FRAMES = 96;
export const FPS = 24;

const TAU = Math.PI * 2;
const ROW = 128; // splats per texture row
const TEX = 5; // texels per splat
const FOV = 0.55;
const DIST = 4.3;
const TARGET = [0, 0.95, 0];

/* ------------------------------------------------------------------ maths */
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => mul(a, 1 / (len(a) || 1));
const mix = (a, b, t) => a + (b - a) * t;
const mix3 = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => {
	const t = clamp((x - a) / (b - a), 0, 1);
	return t * t * (3 - 2 * t);
};
const frameOf = (X, Y, Z, O) => [...X, 0, ...Y, 0, ...Z, 0, ...O, 1];
const xv = (m, v) => [
	m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
	m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
	m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
];
const xf = (m, p) => add(xv(m, p), [m[12], m[13], m[14]]);

// Ry(yaw) * Rx(pitch) * Rz(roll), origin o
function rot(yaw, pitch, roll, o) {
	const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
	const cr = Math.cos(roll), sr = Math.sin(roll);
	const a = [[cr, -sr, 0], [cp * sr, cp * cr, -sp], [sp * sr, sp * cr, cp]];
	const col = (c) => [cy * a[0][c] + sy * a[2][c], a[1][c], -sy * a[0][c] + cy * a[2][c]];
	return frameOf(col(0), col(1), col(2), o);
}

// Limb frame: origin at the parent joint, -Y towards the child, Z = front.
function limb(top, bottom, front) {
	const Y = unit(sub(top, bottom));
	const Z = unit(sub(front, mul(Y, dot(front, Y))));
	return frameOf(cross(Y, Z), Y, Z, top);
}

function ik(h, t, l1, l2, pole) {
	let d = sub(t, h);
	const max = (l1 + l2) * 0.998;
	let L = len(d);
	if (L > max) { d = mul(d, max / L); L = max; }
	const u = mul(d, 1 / L);
	const a = (l1 * l1 - l2 * l2 + L * L) / (2 * L);
	const p = unit(sub(pole, mul(u, dot(pole, u))));
	const k = add(add(h, mul(u, a)), mul(p, Math.sqrt(Math.max(0, l1 * l1 - a * a))));
	return [k, add(h, d), p];
}

/* --------------------------------------------------------------- skeleton */
// 0 pelvis 1 chest 2 head | 3-5 left arm | 6-8 right arm | 9-11 left leg | 12-14 right leg | 15 floor
const REST = [
	[0, 0.95, 0], [0, 1.05, 0], [0, 1.49, 0],
	[0.175, 1.405, 0], [0.175, 1.115, 0], [0.175, 0.865, 0],
	[-0.175, 1.405, 0], [-0.175, 1.115, 0], [-0.175, 0.865, 0],
	[0.088, 0.915, 0], [0.088, 0.495, 0], [0.088, 0.085, 0],
	[-0.088, 0.915, 0], [-0.088, 0.495, 0], [-0.088, 0.085, 0],
	[0, 0, 0],
];

// One loop = 4 s = 8 beats. Everything is a harmonic of the loop, so it closes perfectly.
function pose(u) {
	const p = u * TAU;
	const s = Math.sin(2 * p), b = Math.cos(8 * p), w4 = Math.sin(4 * p);
	const e = smooth(0, 1, 0.5 - 0.5 * Math.cos(p)); // which arm is up
	const root = [0.085 * s, 0.922 - 0.022 * b, 0.012 * w4];
	const P = rot(0.2 * s, 0.05, 0.07 * s, root);
	const C = rot(-0.28 * s, 0.06 + 0.03 * b, -0.08 * s, xf(P, [0, 0.1, 0]));
	const N = rot(0.25 * s, 0.05 + 0.06 * b, 0.05 * s, xf(C, [0, 0.44, 0]));
	const F = [P, C, N];
	for (const side of [1, -1]) {
		const k = side > 0 ? e : 1 - e;
		const S = xf(C, [side * 0.175, 0.355, 0]);
		const low = [side * 0.16, -0.2 + 0.045 * b, 0.27];
		const high = [side * 0.15 + 0.09 * w4, 0.45 + 0.025 * b, 0.07];
		const pole = mix3([side * 0.6, -0.6, -0.55], [side, -0.15, -0.25], k);
		const swing = Math.sin(Math.PI * k); // outwards on the way up, clear of the face
		const reach = add(mix3(low, high, k), [side * 0.15 * swing, -0.03 * swing, 0.05 * swing]);
		const [K, W, q] = ik(S, add(S, xv(C, reach)), 0.29, 0.25, xv(C, pole));
		const front = mul(q, -1);
		const fore = limb(K, W, front);
		const wave = 0.45 * k * Math.sin(4 * p + 0.7);
		const Y = unit(add([fore[4], fore[5], fore[6]], mul([fore[0], fore[1], fore[2]], wave)));
		F.push(limb(S, K, front), fore, limb(W, sub(W, Y), front));
	}
	for (const side of [1, -1]) {
		const free = Math.max(0, -side * s); // the unloaded foot steps in and taps
		const arc = Math.sin(Math.PI * free) ** 2 * 0.06;
		const A = [side * (0.135 - 0.085 * free), 0.085 + 0.045 * free + arc, 0.05 * free];
		const [K, An, q] = ik(xf(P, [side * 0.088, -0.035, 0]), A, 0.42, 0.41, [side * 0.28, 0, 1]);
		F.push(limb(xf(P, [side * 0.088, -0.035, 0]), K, q), limb(K, An, q), rot(side * 0.25, 0.42 * free, 0, An));
	}
	F.push(frameOf([1, 0, 0], [0, 1, 0], [0, 0, 1], [root[0], 0, 0]));
	return F;
}

function writeBones(u, out) {
	pose(u).forEach((m, i) => {
		const t = xv(m, REST[i]);
		out.set(m, i * 16);
		for (let k = 0; k < 3; k++) out[i * 16 + 12 + k] = m[12 + k] - t[k];
	});
}

/* ------------------------------------------------------------- the figure */
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
const ORANGE = hex('#ff7a1a'), DENIM = hex('#5479a3'), CREAM = hex('#f1e7d2'), SKIN = hex('#d69d79');
const HAIR = hex('#4a2f22'), INK = hex('#1f1512'), LIPS = hex('#a45a49');

function build() {
	const out = [];
	let seed = 20261223;
	const rnd = () => {
		seed = (seed + 0x6d2b79f5) | 0;
		let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
	const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(TAU * rnd());
	const hash = (x, y, z) => {
		const h = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453;
		return h - Math.floor(h);
	};
	const noise = (x, y, z) => {
		const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z);
		const f = [x - X, y - Y, z - Z].map((t) => t * t * (3 - 2 * t));
		const l = (i, j) => mix(hash(X, Y + i, Z + j), hash(X + 1, Y + i, Z + j), f[0]);
		return mix(mix(l(0, 0), l(1, 0), f[1]), mix(l(0, 1), l(1, 1), f[1]), f[2]);
	};

	// Low-discrepancy samples (R2 sequence): even coverage, so the cloth has no holes.
	const spread = () => {
		let u = rnd(), v = rnd();
		return () => [(u = (u + 0.7548776662466927) % 1), (v = (v + 0.5698402909980532) % 1)];
	};

	const put = (p, n, size, c, [a, b = a, w = 0], opacity = 0.93) => {
		let t = unit(cross(n, Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
		const g = rnd() * TAU;
		t = add(mul(t, Math.cos(g)), mul(cross(n, t), Math.sin(g)));
		const s = size * Math.exp(gauss() * 0.2), j = 1 + gauss() * 0.05;
		out.push(...p, s, ...n, 0.55 + 0.45 * rnd(), c[0] * j, c[1] * j, c[2] * j, 0, ...t, 0, a, b, w, opacity);
	};

	// Catmull-Rom profile through [y, ...values], ascending y
	const profile = (pts) => (y) => {
		let i = 0;
		while (i < pts.length - 2 && y > pts[i + 1][0]) i++;
		const a = pts[Math.max(0, i - 1)], b = pts[i], c = pts[i + 1], d = pts[Math.min(pts.length - 1, i + 2)];
		const t = clamp((y - b[0]) / (c[0] - b[0]), 0, 1);
		return b.slice(1).map((_, k) => {
			const [p0, p1, p2, p3] = [a[k + 1], b[k + 1], c[k + 1], d[k + 1]];
			return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t * t * t);
		});
	};

	// Lofted tube: rad(y) -> [rx, rz]
	const tube = (n, y0, y1, rad, { cx = 0, cz = 0, size, fold = 0, color, skin, keep }) => {
		const K = 96, cdf = [0], next = spread();
		for (let i = 0; i < K; i++) cdf.push(cdf[i] + rad(mix(y0, y1, (i + 0.5) / K)).reduce((a, b) => a + b));
		for (let done = 0, guard = 0; done < n && guard < n * 40; guard++) {
			const [u, v] = next(), goal = u * cdf[K], th = v * TAU, c = Math.cos(th), s = Math.sin(th);
			let i = 0;
			while (i < K - 1 && cdf[i + 1] < goal) i++;
			const y = mix(y0, y1, (i + (goal - cdf[i]) / (cdf[i + 1] - cdf[i])) / K);
			const [rx, rz] = rad(y);
			if (keep && !keep(c, s, y)) continue;
			const h = 0.004, up = rad(Math.min(y1, y + h)), dn = rad(Math.max(y0, y - h));
			const dx = (up[0] - dn[0]) / (2 * h), dz = (up[1] - dn[1]) / (2 * h);
			const f = fold ? noise((cx + rx * c) * 17 + 40, y * 11 + 9, rz * s * 17 + 40) : 0.5;
			const r = (f - 0.5) * fold;
			const p = [cx + (rx + r) * c, y, cz + (rz + r) * s];
			const nn = unit([rz * c, -(dz * rx * s * s + dx * rz * c * c), rx * s]);
			put(p, nn, size, mul(color(p, th, y), fold ? 0.72 + 0.56 * f : 1), skin(y));
			done++;
		}
	};

	const blob = (n, c, r, { size, color, bone, keep, warp }) => {
		const kmax = 1 / Math.min(...r), next = spread();
		for (let done = 0, guard = 0; done < n && guard < n * 60; guard++) {
			const [u, v] = next(), q = Math.sqrt(Math.max(0, 1 - (1 - 2 * u) ** 2));
			const d = [q * Math.cos(v * TAU), 1 - 2 * u, q * Math.sin(v * TAU)];
			const g = [d[0] / r[0], d[1] / r[1], d[2] / r[2]];
			if (rnd() * kmax > len(g) || (keep && !keep(d))) continue;
			const p = [c[0] + r[0] * d[0], c[1] + r[1] * d[1], c[2] + r[2] * d[2]];
			if (warp) warp(p, d);
			put(p, unit(g), typeof size === 'function' ? size(p, d) : size, color(p, d), [bone]);
			done++;
		}
	};

	const capsule = (n, a, b, r, { size, color, bone }) => {
		const u = unit(sub(b, a)), L = len(sub(b, a)), next = spread();
		const e1 = unit(cross(u, Math.abs(u[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), e2 = cross(u, e1);
		for (let i = 0; i < n; i++) {
			const [s, v] = next(), t = s * (L + 2 * r) - r; // uniform on the sides and on both caps
			const over = t < 0 ? t : Math.max(0, t - L), k = Math.sqrt(Math.max(0, r * r - over * over));
			const side = mul(add(mul(e1, Math.cos(v * TAU)), mul(e2, Math.sin(v * TAU))), k);
			put(add(add(a, mul(u, t)), side), unit(add(side, mul(u, over))), size, color, [bone]);
		}
	};

	const inEllipse = (x, y, rx, ry) => (x / rx) ** 2 + (y / ry) ** 2 < 1;

	// One large flat Gaussian as floor glow. Index 0: always drawn first, never re-shaded.
	out.push(0, 0.004, 0, 0.4, 0, 1, 0, 1, ...ORANGE, 1, 1, 0, 0, 0, 15, 15, 0, 0.17);

	// Hoodie
	const torso = profile([
		[0.835, 0.176, 0.127], [0.9, 0.187, 0.135], [1.03, 0.174, 0.122], [1.17, 0.171, 0.117],
		[1.28, 0.181, 0.117], [1.36, 0.183, 0.108], [1.42, 0.158, 0.092], [1.47, 0.092, 0.076],
	]);
	tube(4600, 0.835, 1.47, torso, {
		size: 0.0088, fold: 0.016, skin: (y) => [0, 1, smooth(0.97, 1.17, y)],
		color: (p, th, y) => {
			const front = p[2] > 0, ax = Math.abs(p[0]);
			if (y < 0.88) return mul(ORANGE, 0.68 + 0.1 * Math.cos(th * 60));
			if (front && ax < 0.115 && y > 0.93 && y < 1.075) return mul(ORANGE, ax > 0.103 || y > 1.063 ? 0.56 : 0.9);
			return ORANGE;
		},
	});
	blob(620, [0, 1.452, -0.066], [0.108, 0.062, 0.062], { size: 0.0072, bone: 1, color: () => mul(ORANGE, 0.84) });
	tube(360, 1.445, 1.5, profile([[1.445, 0.084, 0.078], [1.475, 0.07, 0.068], [1.5, 0.064, 0.063]]), {
		size: 0.006, color: () => mul(ORANGE, 0.7), skin: () => [1],
	});

	// Hips and trousers
	const denim = (p, th, y) => mul(DENIM, y < 0.095 ? 0.72 : Math.abs(Math.sin(th)) < 0.05 ? 0.72 : 1);
	blob(1000, [0, 0.92, -0.004], [0.152, 0.1, 0.112], { size: 0.0098, bone: 0, color: () => mul(DENIM, 0.9) });
	const leg = profile([
		[0.07, 0.077, 0.084], [0.2, 0.072, 0.078], [0.33, 0.071, 0.077], [0.495, 0.07, 0.075],
		[0.7, 0.083, 0.092], [0.84, 0.08, 0.102], [0.93, 0.062, 0.088],
	]);
	const sleeve = (y) => {
		const r = y > 1.405 ? 0.063 * Math.sqrt(Math.max(0.02, 1 - ((y - 1.405) / 0.057) ** 2))
			: y > 1.115 ? mix(0.054, 0.063, (y - 1.115) / 0.29)
			: y > 0.915 ? mix(0.05, 0.054, (y - 0.915) / 0.2) : 0.041;
		return [r, r];
	};
	for (const side of [1, -1]) {
		const L = side > 0 ? 9 : 12, A = side > 0 ? 3 : 6;
		tube(3000, 0.07, 0.93, leg, {
			cx: side * 0.088, size: 0.0116, fold: 0.018, color: denim,
			skin: (y) => (y > 0.7 ? [0, L, smooth(0.95, 0.82, y)] : [L, L + 1, smooth(0.56, 0.43, y)]),
		});
		// Shoes
		blob(850, [side * 0.088, 0.054, 0.045], [0.047, 0.052, 0.135], {
			size: 0.0064, bone: L + 2,
			color: (p) => (p[1] < 0.03 ? ORANGE : p[2] > 0.03 && p[2] < 0.1 && p[1] > 0.075 ? mul(CREAM, 0.7) : CREAM),
			warp: (p, d) => {
				if (d[2] > 0) p[1] = 0.054 + (p[1] - 0.054) * (1 - 0.3 * d[2]);
				if (p[1] < 0.012) p[1] = 0.008 + rnd() * 0.012;
			},
		});
		// Sleeves and hands
		tube(1750, 0.885, 1.462, sleeve, {
			cx: side * 0.175, size: 0.0088, fold: 0.013, skin: (y) => [A, A + 1, smooth(1.165, 1.065, y)],
			color: (p, th, y) => mul(ORANGE, y < 0.918 ? 0.72 + 0.1 * Math.cos(th * 24) : 1),
		});
		const X = side * 0.175, hand = { size: 0.0042, color: SKIN, bone: A + 2 };
		blob(260, [X, 0.888, 0], [0.039, 0.006, 0.039], { size: 0.006, bone: A + 1, color: () => mul(ORANGE, 0.34) });
		capsule(150, [X, 0.9, 0], [X, 0.845, 0.002], 0.024, { ...hand, bone: A + 1 });
		blob(420, [X, 0.822, 0.002], [0.017, 0.046, 0.039], { size: 0.0046, bone: A + 2, color: () => SKIN });
		[[-0.03, 0.062], [-0.0105, 0.078], [0.0095, 0.082], [0.029, 0.07]].forEach(([z, l]) => {
			capsule(120, [X, 0.792, z], [X - side * 0.012, 0.792 - l, z * 1.35], 0.0088, hand);
		});
		capsule(120, [X, 0.842, 0.03], [X - side * 0.01, 0.785, 0.066], 0.0098, hand);
	}

	// Neck, head, beanie
	tube(420, 1.45, 1.55, () => [0.05, 0.052], { size: 0.0055, color: () => mul(SKIN, 0.86), skin: (y) => [1, 2, smooth(1.47, 1.55, y)] });
	blob(3000, [0, 1.622, 0.012], [0.077, 0.114, 0.094], {
		size: (p) => (p[2] > 0.04 ? 0.0036 : 0.0048), bone: 2, keep: (d) => d[1] < 0.55,
		warp: (p, d) => {
			if (d[1] < 0) { const j = (-d[1]) ** 1.6; p[0] *= 1 - 0.3 * j; }
			if (d[2] > 0) p[2] += 0.02 * Math.exp(-((p[0] / 0.011) ** 2) - ((p[1] - 1.604) / 0.019) ** 2);
		},
		color: (p) => {
			const ax = Math.abs(p[0]), y = p[1];
			if (p[2] > 0.05) {
				if (inEllipse(ax - 0.03, y - 1.63, 0.0125, 0.0068)) return INK;
				if (inEllipse(ax - 0.031, y - 1.652, 0.017, 0.0042)) return HAIR;
				if (inEllipse(p[0], y - 1.567, 0.022, 0.0052)) return LIPS;
				if (inEllipse(ax - 0.044, y - 1.594, 0.018, 0.013)) return mix3(SKIN, hex('#e07b5c'), 0.35);
			}
			return SKIN;
		},
	});
	for (const side of [1, -1]) blob(110, [side * 0.077, 1.618, -0.002], [0.01, 0.027, 0.017], { size: 0.0042, bone: 2, color: () => mul(SKIN, 0.92) });
	tube(620, 1.565, 1.675, () => [0.081, 0.1], { size: 0.0052, cz: 0.004, color: () => HAIR, skin: () => [2], keep: (c, s, y) => s < -0.25 + (y - 1.62) * 2 });
	blob(1500, [0, 1.682, 0.002], [0.09, 0.086, 0.106], { size: 0.005, bone: 2, keep: (d) => d[1] > -0.05, color: (p, d) => mul(CREAM, 0.78 + 0.12 * Math.cos(Math.atan2(d[2], d[0]) * 34)) });
	tube(900, 1.662, 1.706, () => [0.0945, 0.111], { size: 0.005, cz: 0.002, color: (p, th) => mul(CREAM, 0.82 + 0.12 * Math.cos(th * 34)), skin: () => [2] });

	return new Float32Array(out);
}

/* ---------------------------------------------------------------- shaders */
const PROJ = `
uniform mat4 V;
uniform vec4 P;   // focal length (px), unused, centre offset (ndc)
uniform vec2 R;   // viewport (px)`;

const SPLAT_VS = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
layout(location=0) in vec2 q;
layout(location=1) in uint id;
uniform sampler2D T;
uniform mat4 B[16];
uniform vec2 uRange;
uniform ivec2 uMode;   // render mode below / above the wipe
uniform float uWipe;
${PROJ}
out vec2 vq; out vec4 vc;
vec3 inferno(float t){
  const vec3 c0=vec3(.000219,.001651,-.019481),c1=vec3(.106513,.563956,3.932712),c2=vec3(11.602493,-3.972854,-15.942394),
  c3=vec3(-41.703996,17.436399,44.354145),c4=vec3(77.162936,-33.402359,-81.807309),c5=vec3(-71.319428,32.626064,73.209520),c6=vec3(25.131126,-12.242669,-23.070325);
  return c0+t*(c1+t*(c2+t*(c3+t*(c4+t*(c5+t*c6)))));
}
void main(){
  int i=int(id), x=(i%${ROW})*${TEX}, y=i/${ROW};
  vec4 a=texelFetch(T,ivec2(x,y),0), b=texelFetch(T,ivec2(x+1,y),0), c=texelFetch(T,ivec2(x+2,y),0),
       d=texelFetch(T,ivec2(x+3,y),0), e=texelFetch(T,ivec2(x+4,y),0);
  mat4 M=B[int(e.x)]*(1.-e.z)+B[int(e.y)]*e.z;
  vec3 wp=(M*vec4(a.xyz,1.)).xyz, vp=(V*vec4(wp,1.)).xyz;
  float z=-vp.z;
  vq=vec2(9.); vc=vec4(0.);
  if(z<.15){ gl_Position=vec4(2.,2.,2.,1.); return; }
  vec3 n=normalize(mat3(M)*b.xyz), t=mat3(M)*d.xyz; t=normalize(t-n*dot(t,n));
  vec3 bt=cross(n,t);
  float s1=a.w, s2=a.w*b.w, s3=a.w*.22, op=e.w;
  int m=wp.y>uWipe?uMode.y:uMode.x;
  bool floorGlow=c.w>.5;
  if(m==3&&!floorGlow){ s1=s2=s3=.0021; op=1.; }
  mat3 V3=mat3(V);
  vec3 v1=V3*(t*s1), v2=V3*(bt*s2), v3=V3*(n*s3);
  // Jacobian of the perspective projection applied to the three principal axes
  float f=P.x, k=1./(z*z);
  vec2 u1=f*(v1.xy/z+vp.xy*v1.z*k), u2=f*(v2.xy/z+vp.xy*v2.z*k), u3=f*(v3.xy/z+vp.xy*v3.z*k);
  float A=u1.x*u1.x+u2.x*u2.x+u3.x*u3.x+.2, C=u1.y*u1.y+u2.y*u2.y+u3.y*u3.y+.2, X=u1.x*u1.y+u2.x*u2.y+u3.x*u3.y;
  float h=.5*(A+C), r=sqrt(max(0.,.25*(A-C)*(A-C)+X*X)), l1=h+r, l2=max(h-r,.05);
  vec2 e1=abs(X)>1e-5?normalize(vec2(X,l1-A)):(A>=C?vec2(1.,0.):vec2(0.,1.));
  vec2 off=(e1*sqrt(l1)*q.x+vec2(-e1.y,e1.x)*sqrt(l2)*q.y)*3.;
  gl_Position=vec4((vp.xy/z*f+off)/(R*.5)+P.zw,0.,1.);
  vq=q*3.;

  vec3 nv=normalize(V3*n); float facing=dot(nv,normalize(-vp));
  vec3 amb=mix(vec3(.24,.21,.23),vec3(.52,.55,.62),n.y*.5+.5);
  float key=max(0.,dot(n,normalize(vec3(.5,.7,.62))));
  float rim=pow(1.-clamp(facing,0.,1.),2.)*smoothstep(-.1,.8,dot(nv,normalize(vec3(-.9,.35,-.1))));
  vec3 rgb=c.rgb*(amb+vec3(1.,.94,.86)*key*.82)+vec3(.31,.82,.77)*rim*.8;
  vec3 col=rgb;
  if(m==1) col=nv*.5+.5;
  else if(m==2) col=inferno(clamp(.96-.72*(z-uRange.x)/(uRange.y-uRange.x),0.,1.));
  else if(m==3) col=rgb*1.35+.06;
  col+=vec3(1.,.5,.15)*exp(-pow((wp.y-uWipe)/.022,2.));
  if(floorGlow) col=c.rgb; else op*=smoothstep(-.28,.02,facing);
  vc=vec4(col,op);
}`;

const SPLAT_FS = `#version 300 es
precision highp float;
in vec2 vq; in vec4 vc; out vec4 o;
void main(){ float r=dot(vq,vq); if(r>9.) discard; float a=vc.a*exp(-.5*r); o=vec4(vc.rgb*a,a); }`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location=0) in vec4 p;   // xyz, kind: 0 floor grid, 1 capture camera
${PROJ}
out vec4 vc; out vec2 vg;
void main(){
  vec3 v=(V*vec4(p.xyz,1.)).xyz; float z=-v.z;
  gl_Position=vec4(v.xy*P.x/(R*.5)+P.zw*z,z-.2,z);
  bool cam=p.w>.5;
  vc=cam?vec4(1.,.66,.40,.62*smoothstep(3.4,5.4,z)):vec4(.72,.77,.86,.26);
  vg=cam?vec2(0.):p.xz;
}`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 vc; in vec2 vg; out vec4 o;
void main(){ float a=vc.a*(1.-smoothstep(.7,3.,length(vg))); o=vec4(vc.rgb*a,a); }`;

function sceneLines() {
	const v = [];
	const seg = (a, b, k) => v.push(...a, k, ...b, k);
	for (let i = -6; i <= 6; i++) {
		seg([i * 0.5, 0, -3], [i * 0.5, 0, 3], 0);
		seg([-3, 0, i * 0.5], [3, 0, i * 0.5], 0);
	}
	for (let i = 0; i < 10; i++) {
		const az = (i / 10) * TAU + 0.3;
		const o = [Math.sin(az) * 2.1, i % 2 ? 2.15 : 0.62, Math.cos(az) * 2.1];
		const d = unit(sub([0, 1, 0], o)), r = unit(cross(d, [0, 1, 0])), u = cross(r, d);
		const at = (x, y) => add(add(add(o, mul(d, 0.36)), mul(r, x)), mul(u, y));
		const c = [at(-0.15, 0.1), at(0.15, 0.1), at(0.15, -0.1), at(-0.15, -0.1)];
		c.forEach((p, j) => { seg(o, p, 1); seg(p, c[(j + 1) % 4], 1); });
	}
	return new Float32Array(v);
}

/* ----------------------------------------------------------------- player */
export function mount(canvas, { onFrame, reduced = false } = {}) {
	const gl = canvas.getContext('webgl2', { alpha: true, antialias: true, premultipliedAlpha: true });
	if (!gl) return null;

	const program = (vs, fs) => {
		const p = gl.createProgram();
		for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
			const s = gl.createShader(type);
			gl.shaderSource(s, src);
			gl.compileShader(s);
			if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
			gl.attachShader(p, s);
		}
		gl.linkProgram(p);
		if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
		return { p, u: (n) => gl.getUniformLocation(p, n) };
	};
	const splat = program(SPLAT_VS, SPLAT_FS), line = program(LINE_VS, LINE_FS);
	const names = (pr, list) => Object.fromEntries(list.map((n) => [n, pr.u(n)]));
	const us = names(splat, ['T', 'B', 'V', 'P', 'R', 'uRange', 'uMode', 'uWipe']);
	const ul = names(line, ['V', 'P', 'R']);

	const src = build(), STR = TEX * 4, N = src.length / STR;
	const rows = Math.ceil(N / ROW), texels = new Float32Array(ROW * TEX * rows * 4);
	texels.set(src);
	gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
	gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, ROW * TEX, rows, 0, gl.RGBA, gl.FLOAT, texels);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

	const order = new Uint32Array(N), depth = new Float32Array(N), bins = new Uint32Array(4097);
	const vaoS = gl.createVertexArray();
	gl.bindVertexArray(vaoS);
	gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
	gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
	gl.enableVertexAttribArray(0);
	gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
	const orderBuf = gl.createBuffer();
	gl.bindBuffer(gl.ARRAY_BUFFER, orderBuf);
	gl.bufferData(gl.ARRAY_BUFFER, order.byteLength, gl.DYNAMIC_DRAW);
	gl.enableVertexAttribArray(1);
	gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
	gl.vertexAttribDivisor(1, 1);

	const lines = sceneLines(), vaoL = gl.createVertexArray();
	gl.bindVertexArray(vaoL);
	gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
	gl.bufferData(gl.ARRAY_BUFFER, lines, gl.STATIC_DRAW);
	gl.enableVertexAttribArray(0);
	gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);

	let W = 1, H = 1, wide = false, dirty = true;
	const resize = () => {
		const r = canvas.getBoundingClientRect();
		const d = Math.min(devicePixelRatio || 1, 2, Math.sqrt(3.6e6 / Math.max(1, r.width * r.height)));
		W = canvas.width = Math.max(1, Math.round(r.width * d));
		H = canvas.height = Math.max(1, Math.round(r.height * d));
		wide = r.width >= 960;
		dirty = true;
	};
	new ResizeObserver(resize).observe(canvas);
	resize();

	const B = new Float32Array(256), view = new Float32Array(16), rowsB = new Float32Array(64);
	let frame = 0, clock = 0, playing = !reduced, yaw = 0.5, pitch = 0.1, spin = 0, dragging = false;
	const mode = [reduced ? 0 : 3, 0];
	let wipe = reduced ? 1 : -0.35; // starts as a point cloud, then scans into colour
	let wipeTime = 1.5;

	// Counting sort, far to near. Splat 0 (floor glow) stays first.
	function sort(fwd, eye) {
		for (let b = 0; b < 16; b++) {
			for (let c = 0; c < 4; c++) rowsB[b * 4 + c] = fwd[0] * B[b * 16 + c * 4] + fwd[1] * B[b * 16 + c * 4 + 1] + fwd[2] * B[b * 16 + c * 4 + 2];
		}
		let lo = 1e9, hi = -1e9;
		for (let i = 1, o = STR; i < N; i++, o += STR) {
			const x = src[o], y = src[o + 1], z = src[o + 2], a = src[o + 16] * 4, b = src[o + 17] * 4, w = src[o + 18];
			let d = rowsB[a] * x + rowsB[a + 1] * y + rowsB[a + 2] * z + rowsB[a + 3];
			if (w > 0) d += (rowsB[b] * x + rowsB[b + 1] * y + rowsB[b + 2] * z + rowsB[b + 3] - d) * w;
			depth[i] = d;
			if (d < lo) lo = d;
			if (d > hi) hi = d;
		}
		const k = 4095 / (hi - lo || 1);
		bins.fill(0);
		for (let i = 1; i < N; i++) bins[((hi - depth[i]) * k | 0) + 1]++;
		for (let i = 1; i < 4097; i++) bins[i] += bins[i - 1];
		order[0] = 0;
		for (let i = 1; i < N; i++) order[1 + bins[(hi - depth[i]) * k | 0]++] = i;
		const e = dot(fwd, eye);
		return [lo - e, hi - e];
	}

	function draw() {
		const cp = Math.cos(pitch);
		const eye = add(TARGET, [DIST * Math.sin(yaw) * cp, DIST * Math.sin(pitch), DIST * Math.cos(yaw) * cp]);
		const z = unit(sub(eye, TARGET)), x = unit(cross([0, 1, 0], z)), y = cross(z, x);
		view.set([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
		writeBones(frame / FRAMES, B);
		const range = sort(mul(z, -1), eye);
		const f = H / 2 / Math.tan(FOV / 2);
		const P = [f, 0, wide ? 0.4 : 0, wide ? 0.1 : 0];

		gl.viewport(0, 0, W, H);
		gl.clearColor(0, 0, 0, 0);
		gl.clear(gl.COLOR_BUFFER_BIT);
		gl.enable(gl.BLEND);
		gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

		gl.useProgram(line.p);
		gl.uniformMatrix4fv(ul.V, false, view);
		gl.uniform4fv(ul.P, P);
		gl.uniform2f(ul.R, W, H);
		gl.bindVertexArray(vaoL);
		gl.drawArrays(gl.LINES, 0, lines.length / 4);

		gl.useProgram(splat.p);
		gl.uniform1i(us.T, 0);
		gl.uniformMatrix4fv(us.B, false, B);
		gl.uniformMatrix4fv(us.V, false, view);
		gl.uniform4fv(us.P, P);
		gl.uniform2f(us.R, W, H);
		gl.uniform2fv(us.uRange, range);
		gl.uniform2i(us.uMode, mode[0], mode[1]);
		gl.uniform1f(us.uWipe, wipe >= 1 ? -9 : mix(2.2, -0.12, clamp(wipe, 0, 1)));
		gl.bindVertexArray(vaoS);
		gl.bindBuffer(gl.ARRAY_BUFFER, orderBuf);
		gl.bufferSubData(gl.ARRAY_BUFFER, 0, order);
		gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
	}

	let raf = 0, last = 0, visible = true;
	const loop = (now) => {
		const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
		last = now;
		if (playing) {
			clock += dt;
			const n = Math.floor(clock * FPS) % FRAMES;
			if (n !== frame) { frame = n; dirty = true; onFrame?.(frame); }
		}
		if (!dragging) {
			spin += ((reduced ? 0 : 0.2) - spin) * Math.min(1, dt * 1.8);
			if (Math.abs(spin) > 1e-3) { yaw += spin * dt; dirty = true; }
		}
		if (wipe < 1) {
			wipe = Math.min(1, wipe + dt / wipeTime);
			if (wipe >= 1) mode[0] = mode[1];
			dirty = true;
		}
		if (dirty) { dirty = false; draw(); }
		raf = visible ? requestAnimationFrame(loop) : 0;
	};
	new IntersectionObserver(([e]) => {
		visible = e.isIntersecting;
		if (visible && !raf) { last = performance.now(); raf = requestAnimationFrame(loop); }
	}).observe(canvas);

	let px = 0, py = 0, pt = 0;
	const release = () => { dragging = false; };
	canvas.addEventListener('pointerdown', (e) => {
		if (e.button) return;
		dragging = true; spin = 0; px = e.clientX; py = e.clientY; pt = e.timeStamp;
		canvas.setPointerCapture(e.pointerId);
	});
	canvas.addEventListener('pointermove', (e) => {
		if (!dragging) return;
		const dx = (px - e.clientX) * 0.0075, dt = Math.max(8, e.timeStamp - pt) / 1000;
		yaw += dx;
		pitch = clamp(pitch + (e.clientY - py) * 0.005, 0.02, 1.1);
		spin = clamp(mix(spin, dx / dt, 0.35), -4, 4);
		px = e.clientX; py = e.clientY; pt = e.timeStamp;
		dirty = true;
	});
	canvas.addEventListener('pointerup', release);
	canvas.addEventListener('pointercancel', release);
	canvas.addEventListener('keydown', (e) => {
		const d = { ArrowLeft: -0.12, ArrowRight: 0.12 }[e.key];
		if (!d) return;
		e.preventDefault();
		yaw += d; dirty = true;
	});

	return {
		count: N,
		get playing() { return playing; },
		play(on) { playing = on; clock = frame / FPS + 1e-4; },
		seek(n) { frame = clamp(n, 0, FRAMES - 1); clock = frame / FPS + 1e-4; dirty = true; },
		setMode(m) {
			if (m === mode[1]) return;
			mode[0] = mode[1]; mode[1] = m;
			wipe = reduced ? 1 : 0; wipeTime = 0.8;
			if (reduced) mode[0] = m;
			dirty = true;
		},
		look(y, p) { yaw = y; pitch = p; spin = 0; dirty = true; },
	};
}
