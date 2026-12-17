# Sign protocol (DRAFT for the canary; not frozen)

Everything you need is in this message: this protocol and one table (its name, OpenML description, columns with data
types, and a frame sentence). Use only your own knowledge and this message. Do not run commands, read files or browse the web.

For every column listed in `prompt.txt`, state the direction of its effect in the frame given by the frame sentence:

- `+`  : higher values of the column go with a higher value of the frame quantity (the probability of the named positive
         class, or the target).
- `-`  : higher values of the column go with a lower value of the frame quantity.
- `none`: no documented direction, a non-monotone or U-shaped relation, or you do not know.

Strength qualifiers ("mostly", "generally") do not change a sign. Answer `none` when unsure.

For `+` or `-` on a real column you must give:
- `class`: `D` (domain literature, or a clinical or technical guideline) or `B` (a published paper on learning with
  directional constraints that states the direction as domain knowledge);
- `citation`: authors, year, title, and a DOI or URL;
- `passage`: a verbatim sentence or two from that source that states the direction;
- `term`: the words in the passage that name the column;
- `cue`: the words in the passage that state the direction;
- optionally `cut`: `{"value": <number>, "passage": "<verbatim passage stating an operating threshold>"}`.

Columns described as constructed scores or measurements need no citation: give only `column` and `sign`.

Output: one JSON array and nothing else, one object per column, keys only from
`column, sign, class, citation, passage, term, cue, cut`.
