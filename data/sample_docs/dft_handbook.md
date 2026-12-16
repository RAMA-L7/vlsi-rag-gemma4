# Design for Test (DFT)

## Scan Chain
Scan chains convert flip-flops into shift registers during test mode. This allows controllability and observability of internal states for manufacturing test.

### Scan Flip-Flop
A scan flip-flop has a scan enable (SE) input. When SE=1, data shifts through the chain. When SE=0, normal functional operation occurs.

## ATPG
Automatic Test Pattern Generation (ATPG) creates test patterns to detect manufacturing faults (stuck-at, transition, path delay faults).

## Fault Coverage
Fault coverage measures the percentage of detectable faults covered by test patterns. Target coverage is typically 95-99% for production designs.

## BIST
Built-In Self-Test (BIST) embeds test generation and response analysis circuitry on-chip. Common BIST approaches include LBIST (logic BIST) and MBIST (memory BIST).

## JTAG Boundary Scan
JTAG (IEEE 1149.1) provides boundary scan cells at I/O pads for board-level testing. The TAP controller manages test operations through TCK, TMS, TDI, and TDO pins.

## Pages
This document spans 9 pages of the DFT Handbook.