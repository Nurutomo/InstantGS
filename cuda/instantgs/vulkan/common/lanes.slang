#pragma once

#if WAVE == 64
typealias Lanes = uint2;
Lanes lanesOf(uint4 ballot) { return ballot.xy; }
Lanes lanesBelow(uint lane)
{
    return lane < 32u ? uint2((1u << lane) - 1u, 0u) : uint2(0xffffffffu, (1u << (lane - 32u)) - 1u);
}
Lanes laneSet(uint lane) { return lane < 32u ? uint2(1u << lane, 0u) : uint2(0u, 1u << (lane - 32u)); }
uint laneCount(Lanes lanes) { return countbits(lanes.x) + countbits(lanes.y); }
uint firstLane(Lanes lanes) { return lanes.x != 0u ? firstbitlow(lanes.x) : 32u + firstbitlow(lanes.y); }
#else
typealias Lanes = uint;
Lanes lanesOf(uint4 ballot) { return ballot.x; }
Lanes lanesBelow(uint lane) { return (1u << lane) - 1u; }
Lanes laneSet(uint lane) { return 1u << lane; }
uint laneCount(Lanes lanes) { return countbits(lanes); }
uint firstLane(Lanes lanes) { return firstbitlow(lanes); }
#endif

Lanes lanesOfBit(uint value, uint bit)
{
    const bool set = (value & bit) != 0u;
    const Lanes ballot = lanesOf(WaveActiveBallot(set));
    return set ? ballot : ~ballot;
}
