Redraw any image as a structured, editable SVG: drop in a chart, a diagram, a CAD drawing or a photo and get back a vector document you can open in any editor. Built for Unlimited-SVG, Baidu's MIT-licensed fine-tune of DeepSeek-OCR, which reads the whole image at 2048 pixels and writes the SVG token by token on a mixture-of-experts decoder that activates about 0.5 B parameters per token.

**Best on exact, flat content.** CAD drawings, charts, tables and flowcharts come back with their geometry and text. Photos become stylized illustrations rather than faithful traces. A dense, dark interface screenshot can come back with invented content, and a light logo on a transparent background disappears, because transparency is flattened onto white first.

**Pick the image type.** Diagram / CAD decodes greedily and gives the same drawing every time; Photo / illustration samples with a seed, which avoids repetitive loops on natural images.

**One file, 6.21 GB.** The model runs on a 12 GB card: about 8.2 GiB while drawing with the default token budget, roughly 160 tokens per second, a simple chart in two or three seconds and a 10,000-token drawing in a little over a minute.

**Trace to SVG for exact copies.** Logos, emblems, icons and other flat-color artwork are traced outline by outline on the CPU, without the model, in a fraction of a second: the colors come from the image itself and the shapes keep their exact geometry.
