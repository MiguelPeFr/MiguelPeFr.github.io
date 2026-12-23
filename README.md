# miguelpefr.github.io

Engineering notes on 3D/4D Gaussian Splatting and coding-agent harnesses: https://miguelpefr.github.io

Built with [Astro](https://astro.build). Every push to `main` deploys to GitHub Pages.

```sh
npm install
npm run dev      # http://localhost:4321, drafts included
npm run build
```

- Posts live in `src/content/blog/`. Anything in `src/content/blog/drafts/` stays on the local machine (git-ignored).
- The home page figure is a small WebGL2 Gaussian player with no dependencies: `src/scripts/player4d.js`. It is procedural, no capture data.
- Post covers are generated from the post id at build time: `src/components/SplatCover.astro`.
