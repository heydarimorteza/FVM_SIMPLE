
## Author

Morteza Heydari

## Notes

This repository documents the numerical implementation used in my master's thesis research on nanofluid heat transfer in micro-annuli.

# Numerical Study of Nanofluid Flow and Heat Transfer in a Micro-Annulus

This repository contains the C++ solver and selected results from my master's thesis on laminar nanofluid flow and heat transfer in an annular microchannel.

The numerical solver is an in-house finite volume code written in C++ using the SIMPLE algorithm for pressure-velocity coupling.

## Problem Description

The study analyzes axisymmetric laminar flow and heat transfer in a concentric micro-annulus.

Two models are compared:

• Constant thermo-physical properties  
• Temperature dependent properties

The objective is to investigate how variable properties and nanoparticle diameter influence:

• Velocity development  
• Temperature field  
• Wall shear stress  
• Heat transfer coefficient  
• Nusselt number

## Numerical Method

The solver uses

• Finite Volume Method  
• SIMPLE algorithm  
• Cylindrical coordinate system  
• Structured grid  

The governing equations solved are

• Continuity equation  
• Momentum equations  
• Energy equation

## Repository Structure
src/ → C++ solver
figures/ → result figures


## Example Results

### Temperature Field
![Temperature](figures/contour_temperature.png)

### Velocity Field
![Velocity](figures/contour_velocity.png)

### Normalized Temperature Profiles
![Temperature profiles](figures/temperature_profiles_normalised.png)

### Normalized Velocity Profiles
![Velocity profiles](figures/velocity_profiles_normalised.png)

## Build

Compile using:
g++ -O2 src/run.cpp -o solver

Run:
./solver
