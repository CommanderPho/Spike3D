---
name: Embed final figure PDFs
overview: After a successful `build`, write each `_final` PDF by embedding its linked placed documents so VectorCraft shows vectors instead of the low-res proxy. The master stays linked so `update` can still relink.
todos:
  - id: embed-helper
    content: Add embed_linked_copy and call it from build instead of shutil.copy2 into _final
    status: completed
  - id: rebuild-figs8
    content: Rebuild figS8 so figures/_final/2026-12-16 has the embedded PDF
    status: in_progress
isProject: false
---

# Embed linked panels in the `_final` PDF

VectorCraft’s canvas shows a low-res proxy for linked Placed Documents. Other viewers already draw the linked PDFs as vectors. `links.embed` (Links → Embed Image) is the GUI step that replaces each linked panel with its vector art. Do that only on the **output** copy.

The master stays linked. `verify_master` and `update` still require `slot:*` objects to be linked Placed Documents.

## Where

In [`linked_figures.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\linked_figures.py) `build`, replace the `shutil.copy2(fig.master_file, dst)` after a successful verify:

```python
dst = out_dir.joinpath(fig.published_name)
r['embed'] = embed_linked_copy(client, fig.master_file, dst)
r['final'] = file_fingerprint(dst)
r['preview'] = _thumb(client, dst, dst.with_suffix('.png'))
```

New helper next to `_thumb`:

```python
def embed_linked_copy(client: VectorCraftClient, src: Path, dst: Path) -> Dict[str, Any]:
```

Steps:

1. `links.list` on `src`. Collect `id`s where `linked` is true (placed documents and any linked rasters).
2. If none, `shutil.copy2(src, dst)` and return `{embedded: [], copied: True}`.
3. Else write a temp beside `dst` (`.{stem}.embedding.pdf`) with `links.embed {ids}` then `file.saveCopy`. `os.replace` into `dst`.
4. If `links.embed` reports leftover `missing` ids, raise so that figure is not published as a proxy PDF.

The master is never rewritten. Static figures with no links keep today’s copy path.

## After the code change

Run `linked_figures.py build --figure figS8 --force` (VectorCraft is often open) so `_final/2026-12-16/figS8_EffectHeuristicFiltering_perTimeBin.pdf` is the embedded copy. Do not add tests (existing workspace rule).

## Not in scope

- Embedding the UneditedSources master
- `includeLinked` on save (keeps raster pixels, still linked; does not replace placed-PDF proxies with vectors)
- Changing VectorCraft preview-proxy ppi (there is no such option)
