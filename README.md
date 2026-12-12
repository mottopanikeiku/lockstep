# lockstep

[**Open lockstep**](https://mottopanikeiku.github.io/lockstep/) to write small CUDA kernels and step through them one warp at a time. The simulator runs in your browser. No GPU or CUDA installation needed.

**First run:** In **Map**, replace the comment with `out[i] = a[i] + 10.0f;` and press **Run**. In **Memory**, choose **Peak**. Follow lanes 7 and 8: their floats are neighbors, but byte 28 and byte 32 fall in different 32-byte sectors. **Next** takes you from the load to the store.

## What changes when you swap x and y?

![Warp 0 reads 32 floats. Across fills four sectors; Down uses two words in each of sixteen sectors. Lane 7 reads a[7] across or a[280] down.](docs/warp-atlas/one-load.svg)

In **Blocks 2D**, a warp spans two rows of 16 threads. Map `threadIdx.x` to the column and eight lanes fill each sector. Map it to the row and only two lanes share each sector. The whole kernel still adds 10 to every float, but this warp now touches four times as many sectors.

Open **Warp atlas** in the game or [use it offline](docs/warp-atlas/README.md). Switch **Across** to **Down**, then try block **(2, 0)**. Which lanes still read?

## Read your run

- **Run** (`Ctrl`/`⌘` + `Enter`) checks fixed examples, not every possible input. Map also tests an array where `a[i]` differs from `i`. Both inputs can raise warnings. The first sets the score; if either fails, you can step through that example instead.
- Solve Map, Zip and Guard in order to unlock the remaining levels, from shared memory reductions to tiled matrix multiplication and attention.
- **Play** replays the run. `Alt` + `←` / `→` steps through instructions. Select a lane in **Threads** to inspect its variables. The editor margin totals cycles by source line.
- In **Memory**, **Prev** and **Next** cycle through completed accesses. **Peak** finds the most expensive one, taking the first in a tie. Focus the diagram and use `←` / `→` to follow active lanes.
- **Share** creates a snapshot. Editing or switching levels clears the link from the address bar. Opening a link leaves your saved draft alone until you edit or run the shared code.

Drafts and progress stay in this browser when local storage is available. Undo applies only to the current document.

Par is the reference solution’s score in **cycles**, **sectors** and **lines of code**. For the loads above, count one issue cycle plus four per sector. These are [teaching costs](docs/cost-model.md), not hardware timings or measured DRAM traffic. [Watch a dot product replay](docs/demo.gif).

## Run locally

With Node.js 22.12+ and npm:

```sh
npm ci
npm run dev
```

Open the `/lockstep/` URL Vite prints. The [parser](src/lang), [compiler IR](src/ir) and [simulator](src/sim) implement a CUDA C subset with branches, loops, shared arrays, barriers, atomics and warp shuffles.

`npm test` runs the unit tests and level checks. For the browser smoke test, run `npx playwright install chromium` once, then `npm run smoke`. With `nvcc` on your path, `npm run nvcc` compiles the starter and reference kernels.

lockstep was inspired by Sasha Rush's [GPU-Puzzles](https://github.com/srush/GPU-Puzzles), which teaches the same ideas through Numba in a notebook. Production builds include lockstep's [MIT license](LICENSE) and `THIRD-PARTY-LICENSES.md`.
