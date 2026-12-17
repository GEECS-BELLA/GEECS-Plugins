# Camera viewers

Several surfaces show a camera's image. They share one set of colour maps,
so an image reads the same wherever you open it. This page lists the viewers,
the colour maps they offer, and where each is defined.

## The viewers

| Viewer | Where | Colour map | Levels and scale |
|---|---|---|---|
| Camera page | Control Room, `/device/camera/<name>` ([Control Room](control_room.md#the-camera-page)) | the shared list, chosen per camera and remembered in this browser | black and white levels, linear / square root / log, auto levels; remembered per camera and per mode (overview, Raw) |
| Camera pop-out | the camera page's **Pop out** | the same as the camera page | the same as the camera page |
| Camera panel viewer | Control Room, a saved panel's **Open** ([Control Room](control_room.md#the-panel-viewer)) | the shared list, chosen per camera (or for **All cameras**) and remembered in this browser; a panel may save its own | black and white levels, linear / square root / log, auto levels; per camera, remembered or saved with the panel |
| Frame panels | GeecsScreens screens ([Operator screens](screens.md)) | the shared list, one choice per panel | black and white levels and an intensity scale per panel |
| Image plotter | Data Portal ([Data Portal](data_portal.md)) | the shared list and more (below), per image | percentile limits; z scale per tile, shared or fixed |

## The colour maps

Every browser viewer (the camera page and pop-out, the camera panel viewer, the frame
panels) offers these, in this order, and opens on the first, **grey**, until
you pick another:

| Name | Shown as | What it is |
|---|---|---|
| `grey` | grey | black to white |
| `viridis`, `magma`, `inferno`, `plasma`, `cividis` | their names | matplotlib's perceptually uniform maps; `cividis` is designed for colour-vision differences |
| `turbo` | turbo | matplotlib's improved rainbow |
| `jet` | jet | the classic rainbow |
| `enhance_low` | enhance low (LabVIEW) | GEECSplotter's LabVIEW table: white, then quickly blue, through purple to red, so the lowest counts get most of the colour change |
| `white_blue_yellow` | white–blue–yellow (LabVIEW) | GEECSplotter's LabVIEW table: white through blue, magenta and red to a pale yellow |
| `ni_binary` | binary (NI) | NI Vision's Binary palette, the LabVIEW camera displays': each 8-bit level its own colour, 15 colours repeating, 0 black and 255 white. For thresholded and labelled images; never blended |

The Data Portal's image plotter offers all of these (`grey` is `gray`
there, matplotlib's spelling) and more classic matplotlib maps besides
(`hot`, `rainbow`, `nipy_spectral`, `gist_ncar` and the others in its list),
in its own order. It opens on *white–blue–yellow*, its plot settings'
default (`image_cmap`), until you pick another.

## Where they are defined

- **The browser viewers** read one registry, `PALETTES` in GeecsWebTheme's
  `static/frame-viewer.js`: each map's name, label and order, and
  `DEFAULT_PALETTE`. A viewer fills its picker with `paletteOptions`, so no
  viewer keeps a list of its own. The perceptual maps are sampled from
  matplotlib at 33 points, so they stay within 5/255 of the Data Portal's
  rendering.
- **The Data Portal** draws with matplotlib. GEECS-Data-Utils'
  `io/colour_tables.py` registers the two LabVIEW tables and `ni_binary`
  under those names; the plotter's list is `CMAPS` in
  `geecs_portal/plotter/images.py`.
- **The tables that exist twice** (the LabVIEW tables and NI's Binary table,
  in `frame-viewer.js` and `colour_tables.py`) and the Portal's list are held
  together by the Data Portal's `tests/test_viewer_palettes.py`: it fails if
  the copies differ or the Portal stops offering any of the browser viewers'
  maps. It lives in the Data Portal because that package depends on the other
  two, so a change to any of the three files runs it.

## Adding a colour map

1. Add it to `MAPS` (or, for a map that must not blend, `STEPPED`) in
   `frame-viewer.js`, and a label in `LABELS` if its name alone would not
   say what it is. Every browser viewer then offers it.
2. Make sure the Data Portal can draw it under the same name: a matplotlib
   map already can; otherwise register it in `colour_tables.py`. Add it to
   the plotter's `CMAPS`.
3. Run the Data Portal's `tests/test_viewer_palettes.py` and GeecsWebTheme's
   tests, and add it to the table above.
