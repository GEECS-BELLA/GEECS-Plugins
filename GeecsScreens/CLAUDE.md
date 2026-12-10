# Authoring Canopy operator screens

The pilot in #1565 uses Canopy Screen IR 1.0 and its pinned renderer. See
[AUTHORING.md](AUTHORING.md) for the offline authoring and test commands.
The existing Control Room YAML screens retain their schema and renderer.

Public examples use synthetic logical device addresses and in-memory fixtures.
A geometry formula may scale a device readback to pixels. Screens may declare a logical target and an explicit command value or a
numeric draft. The preview handles those intents entirely in memory.
Physical models, control decisions and command dispatch belong outside the drawing. IR 1.0
canvas widgets use their supported colour properties. The preview shell uses
GeecsWebTheme tokens. Live operator bindings and shared config validation are
separate from the offline preview's widget capability check.
