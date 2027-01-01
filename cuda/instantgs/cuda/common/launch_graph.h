#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include "common/cuda.h"

namespace launch_graph {

constexpr int kMaxArgs = 40;
constexpr unsigned int kMaxArgBytes = 1280;
constexpr int kMaxRecords = 24;
// A deps value is a mask of earlier records, or the all-ones value that means the record just before.
constexpr unsigned int kAfterPrevious = 0xffffffffu;
constexpr unsigned int recordBit(int i) { return 1u << i; }
static_assert(kMaxRecords < 32, "dependency masks are 32-bit and reserve the all-ones value");
static_assert(CUDART_VERSION >= 12040, "launch_graph updates a graph node's kernel in place: CUDA 12.4 or newer");

// Written on the device: the host may send the next draw while the last one runs.
struct SizedNode
{
	cudaGraphDeviceNode_t node = nullptr;
	size_t arg_bytes = 0;
};
template <unsigned int ARG_BYTES>
struct SizedLaunch : SizedNode
{
	static constexpr unsigned int kArgBytes = ARG_BYTES;
	alignas(8) unsigned char args[ARG_BYTES] = {};
};

struct Record
{
	const void* func;
	dim3 grid, block;
	unsigned int smem;
	unsigned short nargs;
	unsigned short nbytes;
	unsigned short offs[kMaxArgs];
	unsigned int deps;
	int sizer;
	alignas(16) unsigned char bytes[kMaxArgBytes];

	bool sameTopology(const Record& o) const
	{
		return deps == o.deps && sizer == o.sizer && (sizer < 0 || (func == o.func && smem == o.smem));
	}
	bool sameLaunch(const Record& o) const
	{
		return func == o.func && smem == o.smem && nargs == o.nargs && nbytes == o.nbytes && block.x == o.block.x
			&& block.y == o.block.y && block.z == o.block.z && grid.x == o.grid.x && grid.y == o.grid.y
			&& grid.z == o.grid.z && std::memcmp(bytes, o.bytes, nbytes) == 0;
	}
	void fillArgs(void** args) const
	{
		for (int i = 0; i < nargs; ++i)
			args[i] = const_cast<unsigned char*>(bytes) + offs[i];
	}
	SizedNode& sizedNode() { return *reinterpret_cast<SizedNode*>(bytes + offs[nargs - 1]); }
	void copyFrom(const Record& o)
	{
		func = o.func; grid = o.grid; block = o.block; smem = o.smem;
		nargs = o.nargs; nbytes = o.nbytes; deps = o.deps; sizer = o.sizer;
		std::memcpy(offs, o.offs, sizeof(unsigned short) * (size_t)o.nargs);
		std::memcpy(bytes, o.bytes, o.nbytes);
	}
};

template <typename T>
constexpr unsigned int alignUp(unsigned int x)
{
	return (x + (unsigned int)alignof(T) - 1u) / (unsigned int)alignof(T) * (unsigned int)alignof(T);
}

template <typename... P>
constexpr unsigned int argBytes()
{
	unsigned int end = 0;
	((end = alignUp<std::decay_t<P>>(end) + (unsigned int)sizeof(std::decay_t<P>)), ...);
	return end;
}

template <typename... P, typename... A>
void describe(Record& r, void (*kernel)(P...), dim3 grid, dim3 block, unsigned int smem, A&&... a)
{
	static_assert(sizeof...(P) == sizeof...(A), "one argument per kernel parameter");
	static_assert(sizeof...(P) <= (size_t)kMaxArgs, "too many kernel parameters for a launch record");
	static_assert(argBytes<P...>() <= kMaxArgBytes, "kernel arguments exceed the launch record buffer");
	r.func = reinterpret_cast<const void*>(kernel);
	r.grid = grid;
	r.block = block;
	r.smem = smem;
	r.deps = kAfterPrevious;
	r.sizer = -1;
	r.nargs = (unsigned short)sizeof...(P);
	unsigned int end = 0;
	int i = 0;
	((end = alignUp<std::decay_t<P>>(end), r.offs[i++] = (unsigned short)end,
		end += (unsigned int)sizeof(std::decay_t<P>)), ...);
	r.nbytes = (unsigned short)end;
	std::memset(r.bytes, 0, end);
	i = 0;
	((::new (static_cast<void*>(r.bytes + r.offs[i++])) std::decay_t<P>(std::forward<A>(a))), ...);
}

class List
{
public:
	template <typename K, typename... A>
	void add(K kernel, dim3 grid, dim3 block, unsigned int smem, A&&... a)
	{
		describe(recs.at(count), kernel, grid, block, smem, std::forward<A>(a)...);
		++count;
	}
	// `Launch` is the last parameter of the kernel of `sizer`.
	template <typename Launch, typename... P, typename... A>
	void addSized(int sizer, void (*kernel)(P...), dim3 block, unsigned int smem, A&&... a)
	{
		static_assert(argBytes<P...>() <= Launch::kArgBytes, "kernel arguments exceed the sized launch");
		add(kernel, dim3(1), block, smem, std::forward<A>(a)...);
		recs[count - 1].sizer = sizer;
	}
	void setDependencies(int i, unsigned int mask) { recs[i].deps = mask; }
	int count = 0;
	std::array<Record, kMaxRecords> recs;
};

class Graph
{
public:
	static constexpr int kSlots = 6;

	~Graph() { clear(); }

	void clear() noexcept
	{
		for (auto& slot : slots_)
			release(slot);
	}

	void launch(List& list, cudaStream_t stream)
	{
		if (list.count == 0)
			return;
		Slot* s = std::find_if(slots_, std::end(slots_), [&](const Slot& slot) { return matches(slot, list); });
		const bool built = s == std::end(slots_);
		if (built)
			build(*--s, list);
		setSizers(list, *s);
		void* args[kMaxArgs];
		for (int i = 0; i < list.count; ++i)
		{
			const Record& r = list.recs[i];
			Record& in_exec = s->exec_records->recs[i];
			if (r.sizer >= 0 || r.sameLaunch(in_exec))
				continue;
			r.fillArgs(args);
			cudaKernelNodeParams p = params(r, args);
			requireCuda(cudaGraphExecKernelNodeSetParams(s->exec, s->nodes[i], &p), "launch graph update");
			in_exec.copyFrom(r);
		}
		if (built)
			requireCuda(cudaGraphUpload(s->exec, stream), "launch graph upload");
		requireCuda(cudaGraphLaunch(s->exec, stream), "launch graph launch");
		list.count = 0;
		std::rotate(slots_, s, s + 1);
	}

private:
	struct Slot
	{
		std::unique_ptr<List> exec_records;
		cudaGraphNode_t nodes[kMaxRecords] = {};
		cudaGraphDeviceNode_t sized_nodes[kMaxRecords] = {};
		cudaGraph_t graph = nullptr;
		cudaGraphExec_t exec = nullptr;
	};
	Slot slots_[kSlots];

	static cudaKernelNodeParams params(const Record& r, void** args)
	{
		cudaKernelNodeParams p = {};
		p.func = const_cast<void*>(r.func);
		p.gridDim = r.grid;
		p.blockDim = r.block;
		p.sharedMemBytes = r.smem;
		p.kernelParams = args;
		return p;
	}
	static bool matches(const Slot& s, const List& list)
	{
		if (s.exec == nullptr || s.exec_records->count != list.count)
			return false;
		for (int i = 0; i < list.count; ++i)
			if (!list.recs[i].sameTopology(s.exec_records->recs[i]))
				return false;
		return true;
	}
	static void release(Slot& s)
	{
		if (s.exec != nullptr)
			cudaGraphExecDestroy(s.exec);
		if (s.graph != nullptr)
			cudaGraphDestroy(s.graph);
		s.exec = nullptr;
		s.graph = nullptr;
	}
	static void openToDevice(cudaGraphNode_t node, cudaGraphDeviceNode_t& handle)
	{
		const auto attribute = cudaKernelNodeAttributeDeviceUpdatableKernelNode;
		cudaKernelNodeAttrValue value = {};
		value.deviceUpdatableKernelNode.deviceUpdatable = 1;
		requireCuda(cudaGraphKernelNodeSetAttribute(node, attribute, &value), "launch graph sized node");
		requireCuda(cudaGraphKernelNodeGetAttribute(node, attribute, &value), "launch graph sized node");
		handle = value.deviceUpdatableKernelNode.devNode;
	}
	// The last first: the arguments of a sized launch may hold those of a later one.
	static void setSizers(List& list, const Slot& s)
	{
		for (int i = list.count - 1; i >= 0; --i)
			if (const Record& r = list.recs[i]; r.sizer >= 0)
			{
				SizedNode& node = list.recs[r.sizer].sizedNode();
				node = {s.sized_nodes[i], r.nbytes};
				std::memcpy(&node + 1, r.bytes, r.nbytes);
			}
	}
	static void build(Slot& s, const List& list)
	{
		release(s);
		if (!s.exec_records)
			s.exec_records = std::make_unique<List>();
		requireCuda(cudaGraphCreate(&s.graph, 0), "launch graph create");
		void* args[kMaxArgs];
		for (int i = 0; i < list.count; ++i)
		{
			const Record& r = list.recs[i];
			r.fillArgs(args);
			cudaKernelNodeParams p = params(r, args);
			cudaGraphNode_t dep[kMaxRecords];
			size_t ndep = 0;
			if (r.deps == kAfterPrevious)
			{
				if (i > 0)
					dep[ndep++] = s.nodes[i - 1];
			}
			else
			{
				for (int j = 0; j < i; ++j)
					if ((r.deps >> j) & 1u)
						dep[ndep++] = s.nodes[j];
			}
			requireCuda(cudaGraphAddKernelNode(&s.nodes[i], s.graph, ndep > 0 ? dep : nullptr, ndep, &p),
				"launch graph node");
			if (r.sizer >= 0)
				openToDevice(s.nodes[i], s.sized_nodes[i]);
			s.exec_records->recs[i].copyFrom(r);
		}
		s.exec_records->count = list.count;
		requireCuda(cudaGraphInstantiate(&s.exec, s.graph, 0), "launch graph instantiate");
	}
};
}
