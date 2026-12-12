# Warp atlas · Blocks 2D

Choose **Warp atlas** in [lockstep](https://mottopanikeiku.github.io/lockstep/), or download [warp-atlas.html](warp-atlas.html) and open it in a browser. The single file works offline with JavaScript enabled.

![Across fills four sectors; Down uses just two words per sector and touches sixteen.](one-load.svg)

1. Keep **lane 7** selected. Switch **Across** to **Down**. The thread stays at `(7, 0)`, but its address changes from `a[7]` to `a[280]`.
2. Try block **(2, 0)**, warp **0**. Which lanes stop reading? Does the mask change when you switch directions?
3. In block **(0, 2)** select warp **4**. The threads still exist. Why is there no load?

Select a lane or a numbered word, or use **Tab** between groups and the **arrow keys** within a group. The kernel below the diagram changes with the direction. Paste it into **Blocks 2D** after solving Map, Zip and Guard. **Run** scores the whole launch; **Peak** shows the first warp’s load. See the [cost model](../cost-model.md) for what those numbers mean.
