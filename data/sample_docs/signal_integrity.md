# Signal Integrity and Crosstalk

## Crosstalk
Crosstalk is unwanted coupling between adjacent wires due to capacitance. Aggressor nets can inject noise into victim nets, causing glitches, delay changes, or functional failures.

### Victim and Aggressor
- Aggressor: the switching net that couples noise
- Victim: the quiet net that receives noise

### Mitigation
- Increase spacing between critical nets
- Insert shield nets between sensitive signals
- Use lower coupling metal layers for critical signals
- Reduce parallel run length

## Ground Bounce
Ground bounce occurs when multiple outputs switch simultaneously, causing temporary voltage differences between local ground and system ground. It can cause false switching in input buffers.

## Electromagnetic Interference (EMI)
EMI is electromagnetic energy emitted by the design that can interfere with nearby systems. Proper shielding, controlled edge rates, and spread-spectrum clocking reduce EMI.

## Pages
This document spans 6 pages of the Signal Integrity Guide.