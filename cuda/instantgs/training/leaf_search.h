#pragma once

// A backend brings LeafSearch with leafPoint and treeBox, which read its buffers, reduceLeaf, the union over the group,
// and s_query, s_third and s_distance shared by it. Every lane of the group takes the same way through the functions.
IGS_DEVICE float distBoxPoint(IGS_IN(Bounds) box, const vec3 p)
{
	vec3 d;
	IGS_UNROLL
	for (int c = 0; c < 3; ++c)
		d[c] = fmax(fmax(orderedFloat(box.lo[c]) - p[c], p[c] - orderedFloat(box.hi[c])), 0.0f);
	return squaredDistance(d);
}

IGS_DEVICE bool overlaps(IGS_IN(Bounds) a, IGS_IN(Bounds) b)
{
	bool all = true;
	IGS_UNROLL
	for (int c = 0; c < 3; ++c)
		all = all && a.lo[c] <= b.hi[c] && a.hi[c] >= b.lo[c];
	return all;
}

IGS_DEVICE void offerLeaf(IGS_INOUT(LeafSearch) s, const uint32_t leaf, uint32_t queries)
{
	if (queries == 0u)
		return;
	const vec3 candidate = leafPoint(s, leaf * kTreeBoxSize + s.lane);
	for (; queries != 0u; queries &= queries - 1u)
	{
		const uint32_t q = firstbitlow(queries);
		const float d = squaredDistance(candidate - s_query[q]);
		uint32_t nearer = blockBits(s.lane, d < s_third[q]);
		if (nearer == 0u)
			continue;
		s_distance[s.lane] = d;
		IGS_GROUP_BARRIER();
		if (s.lane == q)
		{
			for (; nearer != 0u; nearer &= nearer - 1u)
				insertDistance(s_distance[firstbitlow(nearer)], s.best);
			s_third[q] = s.best.z;
		}
		IGS_GROUP_BARRIER();
	}
}

IGS_DEVICE void searchLeaf(IGS_INOUT(LeafSearch) s, const uint32_t leaf)
{
	offerLeaf(s, leaf, blockBits(s.lane, distBoxPoint(treeBox(s, leaf), s.p) < s.best.z));
}

IGS_CONST uint32_t kAllPoints = kTreeBoxSize;
IGS_CONST int kTreeMaxLevels = 7, kTreeWalkBudget = 128;
IGS_DEVICE uint32_t soughtNodes(IGS_IN(LeafSearch) s, const int level, const uint32_t first, const uint32_t untested,
	const uint32_t q)
{
	const uint32_t node = first + s.lane;
	bool sought = node < levelCount(s.P, level) && node >= ancestorIndex(untested, level);
	if (sought)
	{
		const Bounds box = treeBox(s, levelOffset(s.P, level) + node);
		sought = q == kAllPoints ? overlaps(box, s.bounds) : distBoxPoint(box, s_query[q]) < s_third[q];
	}
	return blockBits(s.lane, sought);
}

// For all 32 points of a leaf, or for point q alone. Returns the first leaf it did not test.
IGS_DEVICE uint32_t walkLeaves(IGS_INOUT(LeafSearch) s, const uint32_t untested, const uint32_t q)
{
	const int top = topLevel(s.P);
	uint32_t pending[kTreeMaxLevels];
	int level = top, tested = 0;
	uint32_t first = 0u;
	pending[top] = soughtNodes(s, top, 0u, untested, q);
	while (true)
	{
		if (pending[level] == 0u)
		{
			if (++level > top)
				return levelCount(s.P, 0);
			first = ancestorIndex(first, 2) * kTreeFanOut;
			continue;
		}
		const uint32_t node = first + firstbitlow(pending[level]);
		pending[level] &= pending[level] - 1u;
		if (level > 0)
		{
			--level;
			first = node * kTreeFanOut;
			pending[level] = soughtNodes(s, level, first, untested, q);
		}
		else if (node + 1u < s.leaf || node > s.leaf + 1u)
		{
			if (q != kAllPoints)
				offerLeaf(s, node, 1u << q);
			else if (tested++ == kTreeWalkBudget)
				return node;
			else
				searchLeaf(s, node);
		}
	}
}

IGS_DEVICE float initialScale(LeafSearch s)
{
	const uint32_t begin = s.leaf * kTreeBoxSize, own = begin + s.lane;
	const bool live = own < s.P;
	s.p = leafPoint(s, own);
	s.best = vec3(live ? asfloat(0x7f7fffffu) : 0.0f);
	for (uint32_t i = begin; i < begin + kTreeBoxSize; ++i)
		if (i != own)
			insertDistance(squaredDistance(leafPoint(s, i) - s.p), s.best);
	s_query[s.lane] = s.p;
	s_third[s.lane] = s.best.z;
	IGS_GROUP_BARRIER();
	if (s.leaf > 0u)
		searchLeaf(s, s.leaf - 1u);
	if (s.leaf + 1u < levelCount(s.P, 0))
		searchLeaf(s, s.leaf + 1u);
	if (live)
	{
		// More than the rounding of a distance and of the root.
		const vec3 radius = vec3(sqrt(s.best.z) * 1.000002f);
		s.bounds.add(s.p - radius);
		s.bounds.add(s.p + radius);
	}
	reduceLeaf(s.bounds);
	const uint32_t untested = walkLeaves(s, 0u, kAllPoints);
	if (untested < levelCount(s.P, 0))
		for (uint32_t q = 0u; q < min(uint32_t(kTreeBoxSize), s.P - begin); ++q)
			walkLeaves(s, untested, q);
	const float distance2 = (s.best.x + s.best.y + s.best.z) / 3.0f;
	return logApprox(sqrt(fmax(distance2, 1e-7f)));
}
