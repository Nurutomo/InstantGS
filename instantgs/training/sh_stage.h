#pragma once

IGS_DEVICE uint32_t stagedDirection(const uint32_t v, const uint32_t lane)
{
	return (v - kRegisterViews) * 6u * kBlockThreads + lane;
}
IGS_DEVICE uint32_t stagedGradient(const uint32_t v, const uint32_t lane)
{
	return stagedDirection(v, lane) + 3u * kBlockThreads;
}

IGS_DEVICE void storeStaged(const uint32_t at, const vec3 value)
{
	sh_batch_view_stage[at] = value.x;
	sh_batch_view_stage[at + kBlockThreads] = value.y;
	sh_batch_view_stage[at + 2u * kBlockThreads] = value.z;
}
IGS_DEVICE vec3 loadStaged(const uint32_t at)
{
	return vec3(sh_batch_view_stage[at], sh_batch_view_stage[at + kBlockThreads],
		sh_batch_view_stage[at + 2u * kBlockThreads]);
}
