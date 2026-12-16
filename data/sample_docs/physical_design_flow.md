# Physical Design Flow

## Overview
Physical design is the process of translating a synthesized netlist into a physical layout on the silicon die. The flow consists of multiple stages: floorplanning, placement, clock tree synthesis (CTS), routing, and signoff.

## Stage 1: Floorplanning
Floorplanning defines the die outline, places I/O pads, positions large macros (SRAM, PLL, memory), and defines power regions. A good floorplan minimizes routing congestion and wirelength while meeting timing constraints.

## Stage 2: Placement
Placement assigns standard cells to specific locations on the die. Global placement determines approximate positions, while detailed placement refines them to legal sites. Placement optimizes for timing, congestion, and power.

## Stage 3: Clock Tree Synthesis (CTS)
CTS builds a balanced clock distribution network from the clock source to all sequential elements. The goal is to minimize clock skew and insertion delay while meeting hold time requirements. Common CTS topologies include H-tree, X-tree, and mesh.

## Stage 4: Routing
Routing connects placed cells using metal layers. Global routing assigns paths, while detailed routing assigns specific tracks and vias. Routing must avoid design rule violations and meet timing constraints.

## Stage 5: Signoff
Signoff includes static timing analysis (STA), design rule check (DRC), layout vs schematic (LVS), power analysis, and signal integrity checks. The design is taped out only after all signoff criteria are met.

## Pages
This document spans 12 pages of the Physical Design Flow manual.