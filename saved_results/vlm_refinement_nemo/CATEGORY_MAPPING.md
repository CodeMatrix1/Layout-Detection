# DocLayout to DocLayNet Category Mapping

## DocLayNet Checkpoint

The DocLayout-YOLO DocLayNet checkpoint emits 0-indexed YOLO class ids. They
map directly to the official 1-indexed DocLayNet COCO category ids:

| YOLO id | DocLayNet COCO id | Category |
|---------|-------------------|----------|
| 0 | 1 | Caption |
| 1 | 2 | Footnote |
| 2 | 3 | Formula |
| 3 | 4 | List-item |
| 4 | 5 | Page-footer |
| 5 | 6 | Page-header |
| 6 | 7 | Picture |
| 7 | 8 | Section-header |
| 8 | 9 | Table |
| 9 | 10 | Text |
| 10 | 11 | Title |

## Generic DocLayout Labels

For generic DocLayout/DocStructBench-style model names, aliases are normalized
to DocLayNet categories before evaluation:

| Detector label | DocLayNet category |
|----------------|--------------------|
| caption | Caption |
| footnote | Footnote |
| formula, equation | Formula |
| list, list item, list-item | List-item |
| page-footer, page footer | Page-footer |
| page-header, page header | Page-header |
| figure, image, picture | Picture |
| section-header, section header, header, heading | Section-header |
| table | Table |
| text, plain text, paragraph | Text |
| title | Title |
