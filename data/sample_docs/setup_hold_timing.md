# Setup and Hold Timing Analysis

## Setup Time
Setup time is the minimum time before the active clock edge that data must be stable at the input of a flip-flop. If data arrives too late, the flip-flop may capture the wrong value, causing a setup violation.

### Setup Slack
Setup slack = Required time - Arrival time
Positive setup slack means timing is met. Negative setup slack indicates a setup violation that must be fixed by optimizing logic, reducing wire delay, or adjusting clock frequency.

## Hold Time
Hold time is the minimum time after the active clock edge that data must remain stable at the input of a flip-flop. If data changes too soon, the flip-flop may capture incorrect data, causing a hold violation.

### Hold Slack
Hold slack = Arrival time - Required time
Positive hold slack means timing is met. Hold violations are independent of clock frequency and must be fixed by adding delay or buffer insertion.

## Timing Paths
Common timing paths include:
- Register-to-register path
- Input-to-register path  
- Register-to-output path
- Input-to-output path

### Critical Path
The critical path is the timing path with the minimum slack (most negative or smallest positive). It determines the maximum operating frequency of the design.

## Pages
This document spans 10 pages of the Timing Analysis Guide.