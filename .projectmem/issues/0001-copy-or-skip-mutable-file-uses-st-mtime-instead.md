# #0001 copy_or_skip_mutable_file uses st_mtime > instead of >= so equal-mtime staged locals/sidecars are re-copied every batch run (~393s) despite skip_if_dest_newer_or_equal=True

- 2026-12-11T18:30:40Z `issue`: copy_or_skip_mutable_file uses st_mtime > instead of >= so equal-mtime staged locals/sidecars are re-copied every batch run (~393s) despite skip_if_dest_newer_or_equal=True [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/pythonScriptTemplating.py:copy_or_skip_mutable_file]
- 2026-12-11T18:30:45Z `attempt`: Changed copy_or_skip_mutable_file skip condition from st_mtime > to >= so equal-mtime locals/sidecars skip after first stage (matches skip_if_dest_newer_or_equal name) (worked)
