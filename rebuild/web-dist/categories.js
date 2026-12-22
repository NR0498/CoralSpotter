'use strict';
// Field-guide notes for the 39 Coralscapes categories (raw IDs 1-39), used on Home and in annotations.
// Short, cautious descriptions: the model segments categories; it does not identify species.

window.CORAL_GUIDE = (() => {
  const groups = [
    { key: 'living', name: 'Living coral', note: 'Reef builders, split by growth form or genus.' },
    { key: 'bleached', name: 'Bleached coral', note: 'Pale coral under stress; it can recover if conditions improve.' },
    { key: 'dead', name: 'Dead coral', note: 'Skeletons that are often overgrown by algae within weeks.' },
    { key: 'algae', name: 'Algae & plants', note: 'One algae category: species are not distinguished.' },
    { key: 'life', name: 'Other reef life', note: 'Animals that live on and around the reef.' },
    { key: 'seabed', name: 'Seabed', note: 'Sand, rubble and hard surfaces between colonies.' },
    { key: 'survey', name: 'Survey & people', note: 'Divers, tapes and frames, plus marine debris.' },
    { key: 'scene', name: 'Scene', note: 'Open water and shadow.' },
  ];
  const notes = {
    1: ['algae', 'Flowering marine plants, not algae, that form meadows on sandy bottoms and shelter young fish.'],
    2: ['survey', 'Marine debris such as plastic or lost fishing gear.'],
    3: ['dead', 'Dead coral without a specific growth form; bare skeleton is quickly colonised by algae.'],
    4: ['bleached', 'Coral that has expelled its symbiotic algae (zooxanthellae) and turned pale, usually from heat stress.'],
    5: ['seabed', 'Loose sediment between reef structures.'],
    6: ['living', 'Living coral that the dataset does not assign to a specific growth form or genus.'],
    7: ['survey', 'Divers or parts of a diver in the frame.'],
    8: ['survey', 'Survey equipment such as quadrat frames, slates or tapes.'],
    9: ['life', 'Reef fish. They move, so they usually cover only small areas of a photo.'],
    10: ['algae', 'Rock, rubble or dead coral overgrown by turf or macroalgae. Rising algae cover often follows coral death. Coralscapes has a single algae category, so different algae are not told apart.'],
    11: ['life', 'Invertebrates and other animals without their own category.'],
    12: ['seabed', 'Hard reef surface that annotators could not classify further.'],
    13: ['scene', 'Open water or distant blue with no seabed visible.'],
    14: ['scene', 'Shadows and areas too dark to interpret.'],
    15: ['survey', 'The measuring tape laid along the survey route.'],
    16: ['bleached', 'Boulder (massive) or brain-like (meandering) coral that has bleached.'],
    17: ['living', 'Living boulder or brain-like corals: slow-growing, long-lived reef builders.'],
    18: ['seabed', 'Loose fragments of broken coral, common after storms, bleaching or physical damage.'],
    19: ['bleached', 'Branching coral that has bleached.'],
    20: ['dead', 'Skeleton of dead branching coral.'],
    21: ['living', 'Fire coral: a hydrozoan rather than a true stony coral, and able to sting.'],
    22: ['living', 'Living coral with tree-like branches; fast-growing but fragile.'],
    23: ['dead', 'Dead boulder or brain-like coral.'],
    24: ['life', 'Giant clams and other bivalves; their mantles can be vividly coloured.'],
    25: ['living', 'Living Acropora (staghorn-type branching coral), among the fastest-growing reef builders.'],
    26: ['life', 'Soft-bodied animals that recycle sediment on the seafloor.'],
    27: ['living', 'Turbinaria coral, a stony coral that grows as plates or scrolls (not the brown alga of the same name).'],
    28: ['living', 'Living plate-shaped Acropora forming flat “tables”.'],
    29: ['life', 'Filter-feeding sponges in many shapes and colours.'],
    30: ['life', 'Soft-bodied relatives of corals; some host clownfish.'],
    31: ['living', 'Living Pocillopora: compact, cauliflower-like branching coral.'],
    32: ['dead', 'Dead table-shaped Acropora.'],
    33: ['bleached', 'Brain-like coral that has bleached.'],
    34: ['living', 'Living Stylophora: small branching “hood” coral.'],
    35: ['life', 'Spiny grazers that help keep algae in check.'],
    36: ['living', 'Living brain coral with meandering ridges.'],
    37: ['dead', 'Dead brain coral.'],
    38: ['life', 'Crown-of-thorns starfish, a coral predator; outbreaks can strip large reef areas.'],
    39: ['life', 'Empty or dead clam shells.'],
  };
  const describe = (id) => (notes[id] ? notes[id][1] : '');
  const groupOf = (id) => (notes[id] ? notes[id][0] : 'scene');
  return { groups, describe, groupOf };
})();
