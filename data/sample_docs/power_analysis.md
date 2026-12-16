# Power Analysis and IR Drop

## Static Power
Static power is consumed even when the circuit is not switching. It is caused by leakage current in transistors. As process nodes shrink below 28nm, leakage becomes a dominant component of total power.

## Dynamic Power
Dynamic power = Alpha × C_load × V_dd² × Frequency
It is consumed when signals switch. Reducing switching activity, load capacitance, supply voltage, or frequency reduces dynamic power.

## IR Drop
IR drop occurs when current flows through the power grid resistance, causing voltage variations across the die. Excessive IR drop can cause timing violations and functional failures.

### Mitigation
- Use wider metal straps for power rails
- Add more power straps and vias
- Place decoupling capacitors near high-switching cells
- Balance current density across the die

## Electromigration (EM)
EM is the gradual displacement of metal atoms due to high current density. It can cause opens or shorts over time. EM rules limit current density based on metal width and length.

## Pages
This document spans 8 pages of the Power Analysis Manual.