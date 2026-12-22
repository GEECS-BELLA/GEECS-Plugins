// Display a decoded frame. The caller supplies the colour table, viewport and
// overlays. This component has no camera connection, timers or write path.
(function (api) {
  "use strict";
  // ---- colour maps: control points [t, r, g, b], interpolated to 256 levels. The perceptual maps are matplotlib's
  // own, sampled at 33 points: interpolated, each stays within 5/255 of matplotlib's own 256 levels, so a camera
  // reads all but the same here as in the Data Portal, which draws them with matplotlib itself.
  const MAPS = {
    grey: [[0, 0, 0, 0], [1, 255, 255, 255]],
    viridis: [[0, 68, 1, 84], [0.03125, 71, 13, 96], [0.0625, 72, 24, 106], [0.09375, 72, 35, 116], [0.125, 71, 45, 123], [0.15625, 69, 55, 129], [0.1875, 66, 64, 134], [0.21875, 62, 73, 137], [0.25, 59, 82, 139], [0.28125, 55, 91, 141], [0.3125, 51, 99, 141], [0.34375, 47, 107, 142], [0.375, 44, 114, 142], [0.40625, 41, 122, 142], [0.4375, 38, 130, 142], [0.46875, 35, 137, 142], [0.5, 33, 145, 140], [0.53125, 31, 152, 139], [0.5625, 31, 160, 136], [0.59375, 34, 167, 133], [0.625, 40, 174, 128], [0.65625, 50, 182, 122], [0.6875, 63, 188, 115], [0.71875, 78, 195, 107], [0.75, 94, 201, 98], [0.78125, 112, 207, 87], [0.8125, 132, 212, 75], [0.84375, 152, 216, 62], [0.875, 173, 220, 48], [0.90625, 194, 223, 35], [0.9375, 216, 226, 25], [0.96875, 236, 229, 27], [1, 253, 231, 37]],
    magma: [[0, 0, 0, 4], [0.03125, 3, 3, 18], [0.0625, 10, 8, 34], [0.09375, 19, 13, 52], [0.125, 29, 17, 71], [0.15625, 41, 17, 90], [0.1875, 54, 16, 107], [0.21875, 68, 15, 118], [0.25, 81, 18, 124], [0.28125, 93, 23, 127], [0.3125, 106, 28, 129], [0.34375, 118, 33, 129], [0.375, 131, 38, 129], [0.40625, 144, 42, 129], [0.4375, 156, 46, 127], [0.46875, 170, 51, 125], [0.5, 183, 55, 121], [0.53125, 196, 60, 117], [0.5625, 208, 65, 111], [0.59375, 220, 72, 105], [0.625, 231, 82, 99], [0.65625, 239, 93, 94], [0.6875, 245, 107, 92], [0.71875, 249, 121, 93], [0.75, 252, 137, 97], [0.78125, 253, 152, 105], [0.8125, 254, 167, 114], [0.84375, 254, 182, 124], [0.875, 254, 196, 136], [0.90625, 254, 211, 149], [0.9375, 253, 226, 163], [0.96875, 252, 240, 178], [1, 252, 253, 191]],
    inferno: [[0, 0, 0, 4], [0.03125, 4, 3, 18], [0.0625, 11, 7, 36], [0.09375, 21, 11, 55], [0.125, 33, 12, 74], [0.15625, 47, 10, 91], [0.1875, 61, 9, 101], [0.21875, 74, 12, 107], [0.25, 87, 16, 110], [0.28125, 100, 21, 110], [0.3125, 113, 25, 110], [0.34375, 125, 30, 109], [0.375, 138, 34, 106], [0.40625, 151, 39, 102], [0.4375, 163, 44, 97], [0.46875, 176, 49, 91], [0.5, 188, 55, 84], [0.53125, 199, 62, 76], [0.5625, 210, 70, 68], [0.59375, 219, 80, 59], [0.625, 228, 90, 49], [0.65625, 235, 102, 40], [0.6875, 241, 115, 29], [0.71875, 246, 128, 19], [0.75, 249, 142, 9], [0.78125, 251, 157, 7], [0.8125, 252, 172, 17], [0.84375, 251, 188, 33], [0.875, 249, 203, 53], [0.90625, 245, 219, 76], [0.9375, 242, 234, 105], [0.96875, 243, 246, 138], [1, 252, 255, 164]],
    plasma: [[0, 13, 8, 135], [0.03125, 34, 6, 144], [0.0625, 49, 5, 151], [0.09375, 63, 4, 156], [0.125, 76, 2, 161], [0.15625, 89, 1, 165], [0.1875, 102, 0, 167], [0.21875, 114, 1, 168], [0.25, 126, 3, 168], [0.28125, 138, 9, 165], [0.3125, 149, 17, 161], [0.34375, 160, 26, 156], [0.375, 170, 35, 149], [0.40625, 179, 44, 142], [0.4375, 188, 53, 135], [0.46875, 196, 62, 127], [0.5, 204, 71, 120], [0.53125, 211, 81, 113], [0.5625, 218, 90, 106], [0.59375, 224, 99, 99], [0.625, 230, 108, 92], [0.65625, 235, 118, 85], [0.6875, 240, 128, 78], [0.71875, 245, 139, 71], [0.75, 248, 149, 64], [0.78125, 251, 161, 57], [0.8125, 253, 172, 51], [0.84375, 254, 184, 44], [0.875, 253, 197, 39], [0.90625, 252, 210, 37], [0.9375, 248, 223, 37], [0.96875, 244, 237, 39], [1, 240, 249, 33]],
    cividis: [[0, 0, 34, 78], [0.03125, 0, 40, 91], [0.0625, 0, 46, 106], [0.09375, 5, 51, 113], [0.125, 26, 56, 111], [0.15625, 39, 62, 110], [0.1875, 50, 67, 109], [0.21875, 59, 73, 108], [0.25, 67, 78, 108], [0.28125, 75, 84, 108], [0.3125, 83, 90, 109], [0.34375, 90, 95, 110], [0.375, 97, 101, 111], [0.40625, 104, 106, 113], [0.4375, 111, 112, 115], [0.46875, 118, 118, 118], [0.5, 125, 124, 120], [0.53125, 132, 130, 121], [0.5625, 140, 136, 120], [0.59375, 147, 142, 120], [0.625, 155, 148, 118], [0.65625, 163, 154, 116], [0.6875, 171, 160, 114], [0.71875, 180, 167, 111], [0.75, 188, 174, 108], [0.78125, 196, 180, 104], [0.8125, 205, 187, 99], [0.84375, 213, 194, 94], [0.875, 222, 201, 88], [0.90625, 231, 209, 80], [0.9375, 240, 216, 70], [0.96875, 249, 224, 58], [1, 254, 232, 56]],
    turbo: [[0, 48, 18, 59], [0.03125, 57, 42, 115], [0.0625, 64, 64, 162], [0.09375, 68, 86, 199], [0.125, 70, 107, 227], [0.15625, 70, 128, 246], [0.1875, 66, 148, 255], [0.21875, 55, 168, 250], [0.25, 40, 188, 235], [0.28125, 28, 205, 216], [0.3125, 24, 221, 194], [0.34375, 31, 233, 175], [0.375, 50, 242, 152], [0.40625, 78, 249, 125], [0.4375, 109, 254, 98], [0.46875, 139, 255, 75], [0.5, 164, 252, 60], [0.53125, 185, 246, 53], [0.5625, 205, 236, 52], [0.59375, 223, 223, 55], [0.625, 238, 207, 58], [0.65625, 248, 190, 57], [0.6875, 253, 172, 52], [0.71875, 254, 150, 43], [0.75, 251, 126, 33], [0.78125, 244, 102, 23], [0.8125, 235, 80, 14], [0.84375, 223, 63, 8], [0.875, 208, 47, 5], [0.90625, 190, 33, 2], [0.9375, 169, 22, 1], [0.96875, 146, 11, 1], [1, 122, 4, 3]],
    jet: [[0, 0, 0, 128], [0.125, 0, 0, 255], [0.375, 0, 255, 255], [0.625, 255, 255, 0], [0.875, 255, 0, 0], [1, 128, 0, 0]],
  };
  // GEECSplotter's LabVIEW colour tables, the ones the portal offers (issue 1256): GEECS-Data-Utils'
  // io/colour_tables.py TABLES, the same RRGGBB hex, lowest value first (the Data Portal's
  // tests/test_viewer_palettes.py holds the two equal). Each becomes a map of its n colours (255 and 253: LabVIEW's under/overflow ends left off),
  // colour i the control point at i / (n - 1).
  const LABVIEW = {
    enhance_low:
      "ffffffe4ecfdc9d8fbaec5f994b2f7799ef55e8bf34377f12864ef2951ed2a3deb2b2ae92c2ae72c2ae52d29e32e29e1" +
      "2f29df3029dd3129db3229d93328d63328d43428d23528d03628ce3728cc3827ca3927c83a27c63a27c43b27c23c27c0" +
      "3d26be3e26bc3f26ba4026b84126b64125b44225b24325b04425af4525ae4625ae4724ad4824ac4824ab4924aa4a24a9" +
      "4b24a94c23a84d23a74e23a64f23a54f23a45023a45122a35222a25322a15422a05522a056219f57219e57219d58219c" +
      "59219b5a219b5b209a5c20995d20985e20975e20975f2096601f95611f94621f93631f92641f92651f91651e90661e8f" +
      "671e8e681e8d691e8d6a1e8c6b1d8b6c1d8a6c1d896d1d896e1d886f1c87701c86711c85721c84731c84731c83741b82" +
      "751b81761b80771b7f781b7f791b7e7a1a7d7a1a7c7b1a7b7c1a7b7d1a7a7e1a797f1978801977811976821976821975" +
      "83187484187385187286187187187188187089176f89176e8a176d8b176d8c176c8d176b8e166a8f1669901668901668" +
      "91166792166693156594156495156496156397156297146198146099145f9a145f9b145e9c145d9d135c9e135b9e135a" +
      "9f135aa01359a11358a21257a31256a41256a51255a51254a61253a71152a81151a91151aa1150ab114fac104ead104d" +
      "ad104cae104caf104bb0104ab10f49b20f48b30f48b40f47b40f46b50f45b60e44b70e43b80e43b90e42ba0e41bb0e40" +
      "bb0d3fbc0d3fbd0d3ebe0d3dbf0d3cc00c3bc10c3ac20c3ac20c39c30c38c40c37c50b36c60b35c70b35c80b34c90b33" +
      "c90b32ca0a31cb0a31cc0a30cd0a2fce0a2ecf0a2dd0092cd0092cd1092bd2092ad30929d40928d50827d60827d70826" +
      "d80825d80824d90723da0723db0722dc0721dd0720de071fdf061edf061ee0061de1061ce2061be3061ae40519e50519" +
      "e60518e60517e70516e80515e90415ea0414eb0413ec0412ed0411ed0310ee0310ef030ff0030ef1030df2030cf3020c" +
      "f4020bf4020af50209f60208f70207f80107f90106fa0105fb0104fb0103fc0102fd0002fe0001ff0000ff0000",
    white_blue_yellow:
      "fafafaf8f8faf6f6faf3f3faf1f1faeeeefaececfae9e9fae7e7fae4e4fae2e2fae0e0faddddfadbdbfad8d8fad6d6fa" +
      "d3d3fad1d1facecefaccccfac9c9fac7c7fbc5c5fbc2c2fbc0c0fbbdbdfbbbbbfbb8b8fbb6b6fbb3b3fbb1b1fbaeaefb" +
      "acacfbaaaafba7a7fba5a5fba2a2fba0a0fb9d9dfb9b9bfb9898fb9696fc9494fc9191fc8f8ffc8c8cfc8a8afc8787fc" +
      "8585fc8282fc8080fc7d7dfc7b7bfc7979fc7676fc7474fc7171fc6f6ffc6c6cfc6a6afc6767fc6565fc6262fd6060fd" +
      "5e5efd5b5bfd5959fd5656fd5454fd5151fd4f4ffd4c4cfd4a4afd4848fd4545fd4343fd4040fd3e3efd3b3bfd3939fd" +
      "3636fd3434fd3131fe2f2ffe2d2dfe2a2afe2828fe2525fe2323fe2020fe1e1efe1b1bfe1919fe1616fe1414fe1212fe" +
      "0f0ffe0d0dfe0a0afe0808fe0505fe0303fe0000fe0200fc0500fa0800f70b00f50e01f31101f01401ee1701ec1901e9" +
      "1c02e71f02e42202e22502e02802dd2b03db2d03d93003d63303d43603d23904cf3c04cd3f04cb4104c84404c64705c3" +
      "4a05c14d05bf5005bc5305ba5606b85806b55b06b35e06b16106ae6407ac6707a96a07a76c07a56f07a27208a075089e" +
      "78089b7b08997e089781099483099286099089098d8c098b8f0a88920a86950a84970a819a0a7f9d0b7da00b7aa30b78" +
      "a60b76a90b73ac0c71ae0c6eb10c6cb40c6ab70c67ba0d65bd0d63c00d60c20d5ec50d5cc80e59cb0e57ce0e55d10e52" +
      "d40e50d60f4dd90f4bdc0f49df0f46e20f44e51042e8103feb103ded103bf01038f31136f61133f91131fc112fff122c" +
      "ff162cff1a2cff1e2cff222cff272cff2b2cff2f2cff332cff372cff3c2cff402cff442cff482cff4c2cff502cff552c" +
      "ff592cff5d2cff612bff652bff6a2bff6e2bff722bff762bff7a2bff7f2bff832bff872bff8b2bff8f2bff942bff982b" +
      "ff9c2bffa02bffa42bffa82bffad2bffb12affb52affb92affbd2affc22affc62affca2affce2affd22affd72affdb2a" +
      "ffdf2affe32affe72affeb2afff02afff42afff82afffb35fffb52fffc6ffffc8cfffda8fffdc5",
  };
  const tablePoints = (hex) => {
    const n = hex.length / 6;
    return Array.from({ length: n }, (_, i) => [i / (n - 1), ...[0, 2, 4].map((k) => parseInt(hex.slice(6 * i + k, 6 * i + k + 2), 16))]);
  };
  for (const [name, hex] of Object.entries(LABVIEW)) MAPS[name] = tablePoints(hex);
  // NI Vision's Binary palette, the LabVIEW camera displays' (issue 1589): the IMAQ Vision Concepts Manual's
  // Table 2-1, 15 colours in 17 cycles over the 8-bit display level, 0 black and 255 white. A stepped map: each
  // level its own colour, never blended, so labelled or thresholded values stay distinct. Named ni_binary, not
  // binary: matplotlib's own "binary" (white to black) is a different map, and the Data Portal draws with matplotlib.
  const NI_BINARY = [
    [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255], [255, 127, 0], [255, 0, 127],
    [127, 255, 0], [127, 0, 255], [0, 127, 255], [0, 255, 127], [255, 127, 127], [127, 255, 127], [127, 127, 255],
  ];
  const STEPPED = { ni_binary: (g) => (g <= 0 ? [0, 0, 0] : g >= 255 ? [255, 255, 255] : NI_BINARY[(g - 1) % 15]) };
  const knownMap = (name) => !!(MAPS[name] || STEPPED[name]);
  // The palettes every camera viewer offers, in this order and with these labels (the camera page, the camera
  // wall, GeecsScreens' frame panels): the one list, so no viewer keeps its own. Each viewer opens on
  // DEFAULT_PALETTE until its operator picks another. The Data Portal offers each of these too, among more
  // (GEECS-Data-Utils' io/colour_tables.py; the Data Portal's tests/test_viewer_palettes.py holds them together).
  // Their order is the maps' own (MAPS, the LabVIEW tables, then the stepped ones); a label where the name alone
  // would not say what it is; the default the first, greyscale.
  const LABELS = { enhance_low: "enhance low (LabVIEW)", white_blue_yellow: "white–blue–yellow (LabVIEW)", ni_binary: "binary (NI)" };
  const PALETTES = Object.freeze([...Object.keys(MAPS), ...Object.keys(STEPPED)].map((id) => Object.freeze({ id, label: LABELS[id] || id, stepped: !!STEPPED[id] })));  // prettier-ignore
  const DEFAULT_PALETTE = PALETTES[0].id;
  // A select offered every palette, in order, labelled; `chosen` selected when known, else the default.
  // A palette renamed since a viewer remembered it, so the choice survives: NI's binary was "binary" until matplotlib's
  // own binary made it ni_binary.
  const RENAMED = { binary: "ni_binary" };
  function paletteOptions(select, remembered) {
    if (!select) return;
    const chosen = RENAMED[remembered] || remembered;
    if (typeof Option === "function" && select.replaceChildren) select.replaceChildren(...PALETTES.map((p) => new Option(p.label, p.id)));
    select.value = knownMap(chosen) ? chosen : DEFAULT_PALETTE; // a page without options (a test's): the value alone
  }
  // The scale bends t in 0..1 after the levels; it stretches the values shown, it adds no range.
  const SCALES = { linear: (t) => t, sqrt: (t) => Math.sqrt(t), log: (t) => Math.log1p(1000 * t) / Math.log1p(1000) };

  function mapColour(points, t) {
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1], b = points[i];
      if (t <= b[0]) {
        const f = (t - a[0]) / (b[0] - a[0] || 1);
        return [1, 2, 3].map((k) => a[k] + f * (b[k] - a[k]));
      }
    }
    return points[points.length - 1].slice(1);
  }

  function clampLevel(raw, lo, hi) {
    const n = Math.round(Number(raw));
    return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : lo;
  }

  // The levels as applied, in counts of the mode's full scale (255 for the JPEG): black below it, white above black.
  function levels(blackRaw, whiteRaw, full = 255) {
    const black = clampLevel(blackRaw, 0, full - 1);
    return { black, white: Math.max(black + 1, clampLevel(whiteRaw, 1, full)) };
  }

  // value 0..full → [r, g, b] x (full + 1), through the levels, the scale, then the map.
  function lut(cmap, scale, blackRaw, whiteRaw, full = 255) {
    const points = MAPS[cmap] || MAPS.grey, step = STEPPED[cmap], bend = SCALES[scale] || SCALES.linear;
    const { black, white } = levels(blackRaw, whiteRaw, full);
    const out = [];
    for (let v = 0; v <= full; v++) {
      const t = bend(Math.min(1, Math.max(0, (v - black) / (white - black))));
      // a stepped map's level as matplotlib's ListedColormap picks it (floor(t * 256), the top one 255): every whole
      // 8-bit level lands on itself, and a value between levels on the same one the Data Portal draws
      out.push(...(step ? step(Math.min(255, Math.floor(t * 256))) : mapColour(points, t).map(Math.round))); // a stepped map: the 8-bit level's own colour
    }
    return out;
  }

  // The frame's values counted in full + 1 bins; a value above the full scale lands in the top bin.
  function histogram(values, full) {
    const hist = new Array(full + 1).fill(0);
    for (let i = 0; i < values.length; i++) { const v = values[i]; hist[v > full ? full : v]++; }
    return hist;
  }

  // Auto levels from a full + 1 bin histogram (0..full): the 0.1 % and 99.9 % points.
  function autoLevels(hist, full = hist.length - 1) {
    const n = hist.reduce((a, b) => a + b, 0);
    let acc = 0, black = 0, white = full;
    for (let v = 0; v <= full; v++) { acc += hist[v]; if (acc > n * 0.001) { black = v; break; } }
    acc = 0;
    for (let v = 0; v <= full; v++) { acc += hist[v]; if (acc >= n * 0.999) { white = v; break; } }
    return levels(black, white, full);
  }

  const TRANSFORMS = {
    None: (x, y) => [x, y],
    Rot90: (x, y, w, h) => [h - 1 - y, x],
    Rot180: (x, y, w, h) => [w - 1 - x, h - 1 - y],
    Rot270: (x, y, w) => [y, w - 1 - x],
    Mirror: (x, y, w) => [w - 1 - x, y],
    Rot90Mirror: (x, y) => [y, x],
    Rot180Mirror: (x, y, w, h) => [x, h - 1 - y],
    Rot270Mirror: (x, y, w, h) => [h - 1 - y, w - 1 - x],
  };
  const SWAPS = new Set(["Rot90", "Rot270", "Rot90Mirror", "Rot270Mirror"]);
  // In transformed sensor coordinates a partial edge bin can be at the start.
  // The difference between padded and true transformed origins is that padding.
  function overviewGeometry(name, w, h, step) {
    const at = Object.hasOwn(TRANSFORMS, name) ? TRANSFORMS[name] : TRANSFORMS.None;
    const [x, y] = at(0, 0, w, h);
    const [px, py] = at(0, 0, Math.ceil(w / step) * step, Math.ceil(h / step) * step);
    return {width: SWAPS.has(name) ? h : w, height: SWAPS.has(name) ? w : h, left: px - x, top: py - y, step};
  }
  // The frame as TRANS1 would hand it on (the MJPEG's, the crosshairs' and the ROI's geometry); null for an unknown name.
  function transformFrame(name, data, w, h) {
    const at = Object.prototype.hasOwnProperty.call(TRANSFORMS, name) ? TRANSFORMS[name] : null;
    if (!at) return null;
    if (name === "None") return { data, width: w, height: h };
    const ow = SWAPS.has(name) ? h : w, oh = SWAPS.has(name) ? w : h;
    const idx = (p) => p[1] * ow + p[0];
    // the mapping is affine, so out index = o0 + x·dx + y·dy
    const o0 = idx(at(0, 0, w, h)), dx = idx(at(1, 0, w, h)) - o0, dy = idx(at(0, 1, w, h)) - o0;
    const out = new data.constructor(data.length);
    for (let y = 0, i = 0; y < h; y++) for (let x = 0, o = o0 + y * dy; x < w; x++, i++, o += dx) out[o] = data[i];
    return { data: out, width: ow, height: oh };
  }

  const knownOrientation = name => Object.hasOwn(TRANSFORMS, name);
  // Sensor coordinates refer to the uncropped detector. Transform only after
  // removing the crop origin, in unbinned pixels, including partial edge bins.
  function sensorToView(frame, view, x, y) {
    const {originX, originY, sw, sh, orientation} = frame;
    if (!knownOrientation(orientation) || ![originX, originY, sw, sh].every(Number.isFinite)) return null;
    const [tx, ty] = TRANSFORMS[orientation](x-originX, y-originY, sw, sh);
    return [view.ox + tx*view.scale, view.oy + ty*view.scale];
  }
  const ASSUMED_FULL = 4095;
  function decodeRaw(buffer, h) {
    const w = Number(h.width), ht = Number(h.height), fs = Number(h.fullScale);
    if (!(Number.isInteger(w) && w > 0 && Number.isInteger(ht) && ht > 0)) return { ok: false, why: "the frame came without its geometry" };
    if (buffer.byteLength !== w * ht * 2) return { ok: false, why: `the frame is ${buffer.byteLength} bytes for ${w}×${ht}` };
    const assumed = !(h.fullScale !== null && h.fullScale !== undefined && Number.isInteger(fs) && fs > 0 && fs <= 65535);
    return { ok: true, data: new Uint16Array(buffer), width: w, height: ht, full: assumed ? ASSUMED_FULL : fs, assumed, tag: h.tag ?? null };
  }

  function relayFrameAge(frame, now) {
    return frame.age + (now - frame.receivedAt) / 1000;
  }

  function paint(data, high, table, out, low = 0) {
    const max = table.length / 3 - 1;
    const factor = max / (high - low);
    for (let i = 0; i < data.length; i++) {
      const sample = data[i], k = 3 * Math.round(Math.min(max, Math.max(0, (sample - low) * factor)));
      const j = i * 4;
      out[j] = table[k]; out[j+1] = table[k+1]; out[j+2] = table[k+2];
      out[j+3] = Number.isFinite(sample) ? 255 : 0;
    }
    return out;
  }

  // ---- the view: view = image * scale + offset (CSS pixels in the viewport)
  const toView = (v, x, y) => [x * v.scale + v.ox, y * v.scale + v.oy];
  const toImage = (v, x, y) => [(x - v.ox) / v.scale, (y - v.oy) / v.scale];
  const FIT_MARGIN = 16, MAX_ZOOM = 40;
  const fitScale = (vw, vh, iw, ih, margin = FIT_MARGIN) => (!iw || !ih ? 1 : Math.max(0.01, Math.min((vw - 2 * margin) / iw, (vh - 2 * margin) / ih)));

  function fit(vw, vh, iw, ih) {
    const scale = fitScale(vw, vh, iw, ih);
    return { scale, ox: (vw - iw * scale) / 2, oy: (vh - ih * scale) / 2, moved: false };
  }

  // Zoom by `factor`, the image point under (cx, cy) staying put; down to half the fit (or 100 %).
  function zoomAt(v, cx, cy, factor, fitted, min = Math.min(1, fitted / 2), max = MAX_ZOOM) {
    const scale = Math.min(max, Math.max(min, v.scale * factor));
    const [ix, iy] = toImage(v, cx, cy);
    return { scale, ox: cx - ix * scale, oy: cy - iy * scale, moved: true };
  }

  function sampleAt(view, cx, cy, width, height, geometry, pixels, columns) {
    const [x, y] = toImage(view, cx, cy).map(n => Math.floor(n + 1e-9));
    if (x < 0 || y < 0 || x >= width || y >= height) return null;
    const col = geometry ? Math.floor((x + geometry.left) / geometry.step) : Math.floor(x * columns / width);
    const row = geometry ? Math.floor((y + geometry.top) / geometry.step) : Math.floor(y * (pixels.length / columns) / height);
    return {x, y, value: pixels[row * columns + col]};
  }

  function create(canvas) {
    const surface = document.createElement("canvas");
    const pixels = surface.getContext("2d");
    const ctx = canvas.getContext("2d");
    let image, frame;
    function setFrame(next, table, low = 0, high = next.full) {
      const {width, height, data} = next;
      if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
          data.length !== width * height || !(high > low)) throw new RangeError("Invalid frame geometry or levels");
      if (!image || surface.width !== width || surface.height !== height) {
        surface.width = width;
        surface.height = height;
        image = pixels.createImageData(width, height);
      }
      paint(data, high, table, image.data, low);
      pixels.putImageData(image, 0, 0);
      frame = next;
    }
    function draw(view, width, height, geometry, dpr = window.devicePixelRatio || 1) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!frame) return;
      ctx.setTransform(dpr * view.scale, 0, 0, dpr * view.scale, dpr * view.ox, dpr * view.oy);
      ctx.imageSmoothingEnabled = view.scale * dpr < 1;
      if (geometry) {
        const {left, top, step} = geometry;
        ctx.drawImage(surface, left / step, top / step, width / step, height / step, 0, 0, width, height);
      } else ctx.drawImage(surface, 0, 0, width, height);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    return {setFrame, draw};
  }
  Object.assign(api, {toView, toImage, FIT_MARGIN, fitScale, fit, zoomAt, sampleAt, paletteNames: PALETTES.map((p) => p.id), PALETTES, DEFAULT_PALETTE, paletteOptions, ASSUMED_FULL, decodeRaw, relayFrameAge, paint, create, MAPS, LABVIEW, NI_BINARY, knownMap, levels, lut, histogram, autoLevels, overviewGeometry, transformFrame, knownOrientation, sensorToView});
})(globalThis.GeecsFrameViewer ||= {});
if (typeof module === "object") module.exports = globalThis.GeecsFrameViewer;
