import { fileURLToPath } from 'node:url';
import { loadDocuments, loadOverview } from '../check.mjs';
import { checkDocuments, expandFixtures } from '../documents.mjs';

const path = relative => fileURLToPath(new URL(relative, import.meta.url));

export async function regressionOverview() {
  const { overview, panels } = await loadOverview(path('../examples/example.overview.json'));
  const first = overview.elements.find(element => element.screen === 'steering-s1');
  first.group = 'Steering magnets';
  const readings = [[0.265, -0.123], [-0.318, 0.156], [0.194, 0.072]];
  for (const [index, currents] of readings.entries()) {
    const station = 'S' + (index + 2);
    const name = 'steering-' + station.toLowerCase();
    // Give each synthetic member independent addresses, labels and fixture samples.
    const pair = JSON.parse(JSON.stringify(panels['steering-s1'])
      .replaceAll('S1', station).replaceAll('steering-s1', name)
      .replaceAll('geecs://Steering', 'geecs://' + station + 'Steering'));
    for (const fixture of pair.fixtures) {
      for (const [axis, value] of [['H', currents[0]], ['V', currents[1]]]) {
        const sample = fixture.channels['geecs://' + station + 'Steering' + axis + '/current'];
        sample.value = value;
      }
    }
    checkDocuments(pair.screen, pair.fixtures);
    panels[name] = pair;
    overview.elements.push({ label: station, screen: name, group: first.group });
  }
  for (const [name, label] of [['axis-motion', 'Motion'], ['moving-drawing', 'Drawing'], ['channel-availability', 'Channels']]) {
    const { screen, fixtures } = await loadDocuments(path('./data/' + name + '.screen.json'));
    panels[name] = { screen, fixtures: expandFixtures(fixtures) };
    overview.elements.push({ label, screen: name });
  }
  return { overview, panels };
}
