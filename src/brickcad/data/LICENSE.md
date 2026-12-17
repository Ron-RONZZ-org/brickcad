# Connection data

brickcad's code is MIT (the LICENSE file at the top of the repository). These files are not. They are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), because they adapt or add to the
[LDCad Shadow Library](https://github.com/RolandMelkert/LDCadShadowLibrary) by Roland Melkert and contributors, which is
under the same licence:

| file | what it is | what was changed |
|---|---|---|
| `data/part_features.json` | which connectors each part has, and how many | counted from the library's connection data and brickcad's overlay by `scripts/build_part_features.py` |
| `overlay/*.dat` | connectors the library lacks, or has in a form that does not fit | written for brickcad in the library's syntax; some lines are the same as the library's |

You may use, change and share them, also commercially, if you credit the source, say what you changed and keep the same
licence. The library itself is not in this repository: `scripts/bootstrap.sh` fetches it.
