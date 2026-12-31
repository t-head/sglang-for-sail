// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the SGLang project
//
// Native HGGC VMM pluggable allocator backing SAIL TorchMemorySaver.
// Adapted from vllm-project/vllm-sail@9d03ada (Apache-2.0).

#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030A0000
#endif
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <hggc.h>
#include <hggc_runtime_api.h>

#include <cstdint>
#include <limits>
#include <new>
#include <unordered_map>

namespace {

struct Segment {
  HGdeviceptr address = 0;
  size_t size = 0;
  HGdevice device = 0;
  HGmemGenericAllocationHandle handle{};
  bool has_handle = false;
  bool mapped = false;
  bool accessible = false;
  bool in_flight = false;
  bool pending_free = false;
};

class ScopedGilRelease {
 public:
  ScopedGilRelease() : state_(PyEval_SaveThread()) {}
  ~ScopedGilRelease() {
    PyEval_RestoreThread(state_);
  }
  ScopedGilRelease(const ScopedGilRelease&) = delete;
  ScopedGilRelease& operator=(const ScopedGilRelease&) = delete;

 private:
  PyThreadState* state_;
};

// Immortal registry so C++ static destruction during interpreter shutdown
// cannot race with late tensor frees arriving through my_free().
// The GIL protects all accesses to this map and Python callbacks.
std::unordered_map<HGdeviceptr, Segment>& segment_map() {
  static auto* map = new std::unordered_map<HGdeviceptr, Segment>();
  return *map;
}

PyObject* on_allocate = nullptr;
PyObject* on_free = nullptr;

bool check(HGresult result, const char* operation) {
  if (result == HGGC_SUCCESS) {
    return true;
  }
  const char* message = nullptr;
  hgGetErrorString(result, &message);
  PyErr_Format(
      PyExc_RuntimeError,
      "%s failed (%d): %s",
      operation,
      static_cast<int>(result),
      message ? message : "unknown error");
  return false;
}

bool check_runtime(hggcError_t result, const char* operation) {
  if (result == hggcSuccess) {
    return true;
  }
  // Drain the thread-local error slot so a caught/retried failure cannot trip
  // a later unrelated kernel launch check.
  (void)hggcGetLastError();
  PyErr_Format(PyExc_RuntimeError, "%s failed: %s", operation, hggcGetErrorString(result));
  return false;
}

class DeviceContext {
 public:
  explicit DeviceContext(HGdevice device) : device_(device) {
    HGcontext current = nullptr;
    if (!check(hgCtxGetCurrent(&current), "hgCtxGetCurrent")) {
      return;
    }
    if (current) {
      HGdevice active = 0;
      if (!check(hgCtxGetDevice(&active), "hgCtxGetDevice")) {
        return;
      }
      if (active == device) {
        ready_ = true;
        return;
      }
    }
    retained_ = check(hgDevicePrimaryCtxRetain(&context_, device), "hgDevicePrimaryCtxRetain");
    pushed_ = retained_ && check(hgCtxPushCurrent(context_), "hgCtxPushCurrent");
    ready_ = pushed_;
  }

  ~DeviceContext() {
    if (pushed_) {
      HGcontext popped = nullptr;
      hgCtxPopCurrent(&popped);
    }
    if (retained_) {
      hgDevicePrimaryCtxRelease(device_);
    }
  }

  explicit operator bool() const {
    return ready_;
  }

 private:
  HGdevice device_;
  HGcontext context_ = nullptr;
  bool ready_ = false;
  bool retained_ = false;
  bool pushed_ = false;
};

HGmemAllocationProp properties(HGdevice device) {
  HGmemAllocationProp prop{};
  prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

bool unmap(Segment& segment) {
  if (segment.mapped) {
    if (!check(hgMemUnmap(segment.address, segment.size), "hgMemUnmap")) {
      return false;
    }
    segment.mapped = false;
    segment.accessible = false;
  }
  if (segment.has_handle) {
    if (!check(hgMemRelease(segment.handle), "hgMemRelease")) {
      return false;
    }
    segment.has_handle = false;
  }
  return true;
}

bool free_segment(Segment& segment) {
  return unmap(segment) && check(hgMemAddressFree(segment.address, segment.size), "hgMemAddressFree");
}

void free_segment_best_effort(Segment& segment) {
  PyObject* exc_type = nullptr;
  PyObject* exc_value = nullptr;
  PyObject* exc_tb = nullptr;
  PyErr_Fetch(&exc_type, &exc_value, &exc_tb);

  DeviceContext context(segment.device);
  if (!context) {
    PyErr_WriteUnraisable(Py_None);
  } else {
    if (segment.mapped && !check_runtime(hggcDeviceSynchronize(), "hggcDeviceSynchronize")) {
      PyErr_WriteUnraisable(Py_None);
    }
    if (segment.mapped) {
      if (check(hgMemUnmap(segment.address, segment.size), "hgMemUnmap")) {
        segment.mapped = false;
        segment.accessible = false;
      } else {
        PyErr_WriteUnraisable(Py_None);
      }
    }
    if (segment.has_handle) {
      if (check(hgMemRelease(segment.handle), "hgMemRelease")) {
        segment.has_handle = false;
      } else {
        PyErr_WriteUnraisable(Py_None);
      }
    }
    if (segment.address) {
      if (check(hgMemAddressFree(segment.address, segment.size), "hgMemAddressFree")) {
        segment.address = 0;
      } else {
        PyErr_WriteUnraisable(Py_None);
      }
    }
  }

  PyErr_Restore(exc_type, exc_value, exc_tb);
}

bool finish_if_pending_free(HGdeviceptr address) {
  auto& map_ref = segment_map();
  auto it = map_ref.find(address);
  if (it == map_ref.end()) {
    return true;
  }
  it->second.in_flight = false;
  if (!it->second.pending_free) {
    return false;
  }
  Segment detached = it->second;
  map_ref.erase(it);
  free_segment_best_effort(detached);
  return true;
}

template <typename Cleanup>
void preserve_error(Cleanup cleanup) {
  PyObject* type = nullptr;
  PyObject* value = nullptr;
  PyObject* traceback = nullptr;
  PyErr_Fetch(&type, &value, &traceback);
  if (!cleanup()) {
    PyErr_WriteUnraisable(Py_None);
  }
  PyErr_Restore(type, value, traceback);
}

bool map(Segment& segment) {
  auto prop = properties(segment.device);
  if (!check(hgMemCreate(&segment.handle, segment.size, &prop, 0), "hgMemCreate")) {
    return false;
  }
  segment.has_handle = true;
  if (!check(hgMemMap(segment.address, segment.size, 0, segment.handle, 0), "hgMemMap")) {
    preserve_error([&] { return unmap(segment); });
    return false;
  }
  segment.mapped = true;
  HGmemAccessDesc access{};
  access.location = prop.location;
  access.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (!check(hgMemSetAccess(segment.address, segment.size, &access, 1), "hgMemSetAccess")) {
    preserve_error([&] { return unmap(segment); });
    return false;
  }
  segment.accessible = true;
  return true;
}

void* allocate(size_t bytes, int device) {
  DeviceContext context(device);
  if (!context) {
    return nullptr;
  }
  auto prop = properties(device);
  size_t granularity = 0;
  if (!check(
          hgMemGetAllocationGranularity(&granularity, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM),
          "hgMemGetAllocationGranularity")) {
    return nullptr;
  }
  if (!bytes || !granularity || bytes > std::numeric_limits<size_t>::max() - (granularity - 1)) {
    PyErr_SetString(PyExc_ValueError, "invalid HGGC allocation size");
    return nullptr;
  }
  Segment segment{};
  segment.device = device;
  segment.size = ((bytes + granularity - 1) / granularity) * granularity;
  if (!check(hgMemAddressReserve(&segment.address, segment.size, 0, 0, 0), "hgMemAddressReserve")) {
    return nullptr;
  }
  if (!map(segment)) {
    preserve_error([&] { return free_segment(segment); });
    return nullptr;
  }
  auto& map_ref = segment_map();
  const HGdeviceptr addr = segment.address;
  const size_t seg_size = segment.size;
  try {
    map_ref.emplace(addr, segment);
  } catch (const std::bad_alloc&) {
    PyErr_NoMemory();
    preserve_error([&] { return free_segment(segment); });
    return nullptr;
  }
  PyObject* result = PyObject_CallFunction(
      on_allocate, "iKK", device, static_cast<unsigned long long>(seg_size), static_cast<unsigned long long>(addr));
  if (!result) {
    auto erase_it = map_ref.find(addr);
    if (erase_it != map_ref.end()) {
      preserve_error([&] { return free_segment(erase_it->second); });
      map_ref.erase(erase_it);
    }
    return nullptr;
  }
  Py_DECREF(result);
  return reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
}

Segment* lookup(unsigned long long address) {
  auto& map_ref = segment_map();
  auto it = map_ref.find(address);
  if (it == map_ref.end() || it->second.pending_free) {
    PyErr_Format(PyExc_KeyError, "unknown HGGC allocation %llu", address);
    return nullptr;
  }
  return &it->second;
}

PyObject* init_module(PyObject*, PyObject* args) {
  PyObject* allocate_callback = nullptr;
  PyObject* free_callback = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &allocate_callback, &free_callback)) {
    return nullptr;
  }
  if (!PyCallable_Check(allocate_callback) || !PyCallable_Check(free_callback)) {
    return PyErr_Format(PyExc_TypeError, "allocator callbacks must be callable");
  }
  if (on_allocate == allocate_callback && on_free == free_callback) {
    Py_RETURN_NONE;
  }
  if (!segment_map().empty()) {
    return PyErr_Format(PyExc_RuntimeError, "HGGC allocator already has live segments");
  }
  Py_INCREF(allocate_callback);
  Py_INCREF(free_callback);
  PyObject* old_allocate = on_allocate;
  PyObject* old_free = on_free;
  on_allocate = allocate_callback;
  on_free = free_callback;
  Py_XDECREF(old_allocate);
  Py_XDECREF(old_free);
  Py_RETURN_NONE;
}

PyObject* suspend(PyObject*, PyObject* args) {
  unsigned long long address = 0;
  unsigned long long backup = 0;
  if (!PyArg_ParseTuple(args, "KK", &address, &backup)) {
    return nullptr;
  }
  auto* segment = lookup(address);
  if (!segment) {
    return nullptr;
  }
  if (segment->in_flight) {
    return PyErr_Format(PyExc_RuntimeError, "HGGC allocation %llu has an operation in flight", address);
  }
  DeviceContext context(segment->device);
  if (!context) {
    return nullptr;
  }
  if (segment->mapped) {
    const size_t seg_size = segment->size;
    hggcError_t sync_err = hggcSuccess;
    hggcError_t copy_err = hggcSuccess;
    segment->in_flight = true;
    {
      ScopedGilRelease release_gil;
      sync_err = hggcDeviceSynchronize();
      if (sync_err == hggcSuccess && backup) {
        copy_err = hggcMemcpy(
            reinterpret_cast<void*>(static_cast<uintptr_t>(backup)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(address)),
            seg_size,
            hggcMemcpyDeviceToHost);
      }
    }
    const bool runtime_ok =
        check_runtime(sync_err, "hggcDeviceSynchronize") && check_runtime(copy_err, "hggcMemcpyDeviceToHost");
    if (finish_if_pending_free(address)) {
      if (!runtime_ok) {
        return nullptr;
      }
      Py_RETURN_NONE;
    }
    if (!runtime_ok) {
      return nullptr;
    }
    segment = lookup(address);
    if (!segment) {
      return nullptr;
    }
  }
  if (!unmap(*segment)) {
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* resume(PyObject*, PyObject* args) {
  unsigned long long address = 0;
  unsigned long long backup = 0;
  if (!PyArg_ParseTuple(args, "KK", &address, &backup)) {
    return nullptr;
  }
  auto* segment = lookup(address);
  if (!segment) {
    return nullptr;
  }
  if (segment->in_flight) {
    return PyErr_Format(PyExc_RuntimeError, "HGGC allocation %llu has an operation in flight", address);
  }
  DeviceContext context(segment->device);
  if (!context) {
    return nullptr;
  }
  const bool was_accessible = segment->accessible;
  if (!was_accessible && (!unmap(*segment) || !map(*segment))) {
    return nullptr;
  }
  if (backup || !was_accessible) {
    const size_t seg_size = segment->size;
    const char* op_name = backup ? "hggcMemcpyHostToDevice" : "hggcMemsetAsync";
    hggcError_t transfer_err = hggcSuccess;
    hggcError_t sync_err = hggcSuccess;
    segment->in_flight = true;
    {
      ScopedGilRelease release_gil;
      if (backup) {
        transfer_err = hggcMemcpy(
            reinterpret_cast<void*>(static_cast<uintptr_t>(address)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(backup)),
            seg_size,
            hggcMemcpyHostToDevice);
      } else {
        // Recycled HGGC physical pages are not guaranteed to be zeroed
        // (unlike NVIDIA cuMemCreate); zero newly mapped unbacked segments so
        // statically zero-initialized KV/request buffers do not expose stale
        // indices or NaN page tails after resume.
        transfer_err = hggcMemsetAsync(reinterpret_cast<void*>(static_cast<uintptr_t>(address)), 0, seg_size, nullptr);
      }
      if (transfer_err == hggcSuccess) {
        // Ensure H2D DMA or zero-fill finishes before Python frees
        // cpu_backup_tensor or launches kernels on non-blocking streams.
        sync_err = hggcDeviceSynchronize();
      }
    }
    const bool runtime_ok = check_runtime(transfer_err, op_name) && check_runtime(sync_err, "hggcDeviceSynchronize");
    if (finish_if_pending_free(address)) {
      if (!runtime_ok) {
        return nullptr;
      }
      Py_RETURN_NONE;
    }
    if (!runtime_ok) {
      auto& map_ref = segment_map();
      auto it = map_ref.find(address);
      if (it != map_ref.end()) {
        it->second.accessible = false;
        preserve_error([&] { return unmap(it->second); });
      }
      return nullptr;
    }
  }
  Py_RETURN_NONE;
}

PyObject* is_mapped(PyObject*, PyObject* args) {
  unsigned long long address = 0;
  if (!PyArg_ParseTuple(args, "K", &address)) {
    return nullptr;
  }
  auto* segment = lookup(address);
  return segment ? PyBool_FromLong(segment->mapped) : nullptr;
}

PyMethodDef methods[] = {
    {"init_module", init_module, METH_VARARGS, nullptr},
    {"suspend", suspend, METH_VARARGS, nullptr},
    {"resume", resume, METH_VARARGS, nullptr},
    {"is_mapped", is_mapped, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_hggc_memory_saver",
    nullptr,
    -1,
    methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) void* my_malloc(size_t bytes, int device, hggcStream_t) {
  if (!Py_IsInitialized()) {
    return nullptr;
  }
  auto gil = PyGILState_Ensure();
  PyObject* exc_type = nullptr;
  PyObject* exc_value = nullptr;
  PyObject* exc_tb = nullptr;
  PyErr_Fetch(&exc_type, &exc_value, &exc_tb);

  void* result = nullptr;
  if (on_allocate) {
    result = allocate(bytes, device);
  } else {
    PyErr_SetString(PyExc_RuntimeError, "HGGC allocator callbacks are missing");
  }
  if (PyErr_Occurred()) {
    PyErr_WriteUnraisable(Py_None);
  }
  PyErr_Restore(exc_type, exc_value, exc_tb);
  PyGILState_Release(gil);
  return result;
}

extern "C" __attribute__((visibility("default"))) void my_free(void* address, size_t, int, hggcStream_t) {
  if (!Py_IsInitialized()) {
    return;
  }
  auto gil = PyGILState_Ensure();
  PyObject* exc_type = nullptr;
  PyObject* exc_value = nullptr;
  PyObject* exc_tb = nullptr;
  PyErr_Fetch(&exc_type, &exc_value, &exc_tb);

  auto& map_ref = segment_map();
  auto it = map_ref.find(reinterpret_cast<uintptr_t>(address));
  if (it != map_ref.end()) {
    auto ptr = it->second.address;
    if (it->second.in_flight) {
      // Defer unmap/free until the in-flight DMA finishes and reacquires the GIL.
      it->second.pending_free = true;
    } else {
      Segment detached = it->second;
      map_ref.erase(it);
      free_segment_best_effort(detached);
    }
    if (on_free) {
      PyObject* result = PyObject_CallFunction(on_free, "K", static_cast<unsigned long long>(ptr));
      Py_XDECREF(result);
    }
  }
  if (PyErr_Occurred()) {
    PyErr_WriteUnraisable(Py_None);
  }
  PyErr_Restore(exc_type, exc_value, exc_tb);
  PyGILState_Release(gil);
}

PyMODINIT_FUNC PyInit__hggc_memory_saver() {
  return PyModule_Create(&module);
}
