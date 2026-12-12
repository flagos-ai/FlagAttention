// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <Python.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/autograd/python_variable.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <runtime/rt.h>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

using Key = std::vector<int64_t>;
static std::map<Key, std::pair<PyObject*, PyObject*>> launches;
struct DirectInfo {
  void* function;
  int64_t workspace_per_block;
  std::string name;
};
static std::map<Key, DirectInfo> direct_launches;
using StreamKey = std::pair<int, void*>;
static std::map<StreamKey, std::vector<at::Tensor>> workspaces;

static bool make_key(PyObject* pq, PyObject* pk, PyObject* pv,
                     PyObject* pl, PyObject* pt, int window, Key& key) {
  if (!(THPVariable_Check(pq) && THPVariable_Check(pk) &&
        THPVariable_Check(pv) && THPVariable_Check(pl) && THPVariable_Check(pt)))
    return false;
  const auto& q = THPVariable_Unpack(pq);
  const auto& k = THPVariable_Unpack(pk);
  const auto& v = THPVariable_Unpack(pv);
  const auto& lengths = THPVariable_Unpack(pl);
  const auto& tables = THPVariable_Unpack(pt);
  if (q.dim() != 3 || k.dim() != 4 || v.dim() != 4 ||
      lengths.dim() != 1 || tables.dim() != 2 || window < 1 || window > 128)
    return false;
  const int64_t batch = q.size(0), hq = q.size(1), dqk = q.size(2);
  const int64_t pages = k.size(0), bs = k.size(1), hkv = k.size(2);
  if (batch < 1 || hkv < 1 || hq < 1 || hq % hkv ||
      (hq / hkv != 8 && hq / hkv != 16) ||
      dqk != 192 || k.size(3) != 192 || v.size(3) != 128 ||
      bs != 16 || pages < 1 || v.size(0) != pages ||
      v.size(1) != bs || v.size(2) != hkv ||
      lengths.size(0) != batch || tables.size(0) != batch ||
      tables.size(1) < 1)
    return false;
  if (q.device().type() != c10::DeviceType::PrivateUse1 ||
      k.device() != q.device() || v.device() != q.device() ||
      lengths.device() != q.device() || tables.device() != q.device())
    return false;
  if ((q.scalar_type() != at::kBFloat16 && q.scalar_type() != at::kHalf) ||
      k.scalar_type() != q.scalar_type() || v.scalar_type() != q.scalar_type() ||
      lengths.scalar_type() != at::kInt || tables.scalar_type() != at::kInt)
    return false;
  if (!q.is_contiguous() || !lengths.is_contiguous() ||
      !tables.is_contiguous() || k.stride(3) != 1 || v.stride(3) != 1)
    return false;
  const uintptr_t ptrs = reinterpret_cast<uintptr_t>(q.data_ptr()) |
      reinterpret_cast<uintptr_t>(k.data_ptr()) |
      reinterpret_cast<uintptr_t>(v.data_ptr()) |
      reinterpret_cast<uintptr_t>(lengths.data_ptr()) |
      reinterpret_cast<uintptr_t>(tables.data_ptr());
  if (ptrs & 15) return false;
  key = {batch, hq, dqk, pages, bs, hkv, v.size(3), tables.size(1),
         k.stride(0), k.stride(1), k.stride(2), v.stride(0),
         v.stride(1), v.stride(2), int64_t(q.scalar_type()),
         int64_t(q.device().index()), window};
  return true;
}

static PyObject* register_launch(PyObject*, PyObject* args) {
  PyObject *q, *k, *v, *lengths, *tables, *launcher, *templ;
  PyObject *function, *workspace, *name;
  int window;
  if (!PyArg_ParseTuple(args, "OOOOOiOOOOO", &q, &k, &v, &lengths,
                        &tables, &window, &launcher, &templ,
                        &function, &workspace, &name)) return nullptr;
  Key key;
  if (!make_key(q, k, v, lengths, tables, window, key)) Py_RETURN_NONE;
  void* func_ptr = PyLong_AsVoidPtr(function);
  int64_t workspace_bytes = PyLong_AsLongLong(workspace);
  const char* kernel_name = PyUnicode_AsUTF8(name);
  if (PyErr_Occurred()) return nullptr;
  auto old = launches.find(key);
  if (old != launches.end()) {
    Py_DECREF(old->second.first);
    Py_DECREF(old->second.second);
    launches.erase(old);
  }
  direct_launches.erase(key);
  if (launches.size() >= 64) {
    for (auto& entry : launches) {
      Py_DECREF(entry.second.first);
      Py_DECREF(entry.second.second);
    }
    launches.clear();
    direct_launches.clear();
  }
  Py_INCREF(launcher);
  Py_INCREF(templ);
  direct_launches.emplace(key, DirectInfo{func_ptr, workspace_bytes, kernel_name});
  launches.emplace(std::move(key), std::make_pair(launcher, templ));
  Py_RETURN_NONE;
}

static PyObject* run_direct(PyObject*, PyObject* args) {
  PyObject *pq, *pk, *pv, *pl, *pt;
  double scale;
  int window;
  if (!PyArg_ParseTuple(args, "OOOOOdi", &pq, &pk, &pv, &pl,
                        &pt, &scale, &window)) return nullptr;
  Key key;
  if (!make_key(pq, pk, pv, pl, pt, window, key)) Py_RETURN_NONE;
  auto entry = direct_launches.find(key);
  if (entry == direct_launches.end()) Py_RETURN_NONE;
  try {
    const auto& q = THPVariable_Unpack(pq);
    const auto& v = THPVariable_Unpack(pv);
    c10::DeviceGuard guard(q.device());
    auto output = at::empty({q.size(0), q.size(1), v.size(3)}, q.options());
    auto stream = c10_npu::getCurrentNPUStream(q.device().index()).stream(false);
    const int32_t grid_x = static_cast<int32_t>(q.size(0));
    const int32_t grid_y = static_cast<int32_t>(THPVariable_Unpack(pk).size(2));
    const uint32_t block_num = static_cast<uint32_t>(grid_x * grid_y);
    auto& info = entry->second;
    auto& pool = workspaces[{q.device().index(), stream}];
    auto bytes = info.workspace_per_block * block_num;
    if (pool.empty() || pool.back().numel() < bytes) {
      pool.push_back(at::empty({bytes}, q.options().dtype(at::kByte)));
    }
    void* workspace_ptr = pool.back().data_ptr();
    void* func = info.function;
    void* ptrs[] = {THPVariable_Unpack(pq).data_ptr(),
                    THPVariable_Unpack(pk).data_ptr(),
                    THPVariable_Unpack(pv).data_ptr(),
                    THPVariable_Unpack(pl).data_ptr(),
                    THPVariable_Unpack(pt).data_ptr(), output.data_ptr()};
    auto launch_call = [=]() -> rtError_t {
      void* ffts_addr = nullptr;
      uint32_t ffts_len = 0;
      rtError_t ret = rtGetC2cCtrlAddr(reinterpret_cast<uint64_t*>(&ffts_addr), &ffts_len);
      if (ret != RT_ERROR_NONE) return ret;
      struct __attribute__((packed)) Args {
        void* ffts_addr __attribute__((aligned(8)));
        void* sync_block_lock __attribute__((aligned(8)));
        void* workspace_addr __attribute__((aligned(8)));
        void* q __attribute__((aligned(8)));
        void* k __attribute__((aligned(8)));
        void* v __attribute__((aligned(8)));
        void* lengths __attribute__((aligned(8)));
        void* tables __attribute__((aligned(8)));
        void* output __attribute__((aligned(8)));
        float scale __attribute__((aligned(4)));
        int32_t grid_x __attribute__((aligned(4)));
        int32_t grid_y __attribute__((aligned(4)));
        int32_t grid_z __attribute__((aligned(4)));
      } packed = {ffts_addr, nullptr, workspace_ptr,
                  ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                  static_cast<float>(scale), grid_x, grid_y, 1};
      return rtKernelLaunch(func, block_num, &packed, sizeof(packed), nullptr, stream);
    };
    at_npu::native::OpCommand cmd;
    cmd.Name(info.name).SetCustomHandler(launch_call).Run();
    return THPVariable_Wrap(output);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyObject* run_cached(PyObject*, PyObject* args) {
  PyObject *pq, *pk, *pv, *pl, *pt;
  double scale;
  int window;
  if (!PyArg_ParseTuple(args, "OOOOOdi", &pq, &pk, &pv, &pl,
                        &pt, &scale, &window)) return nullptr;
  Key key;
  if (!make_key(pq, pk, pv, pl, pt, window, key)) Py_RETURN_NONE;
  auto entry = launches.find(key);
  if (entry == launches.end()) Py_RETURN_NONE;
  try {
    const auto& q = THPVariable_Unpack(pq);
    const auto& v = THPVariable_Unpack(pv);
    c10::DeviceGuard guard(q.device());
    auto output = at::empty({q.size(0), q.size(1), v.size(3)}, q.options());
    auto stream = c10_npu::getCurrentNPUStream(q.device().index()).stream(false);
    PyObject* templ = entry->second.second;
    if (!PyTuple_Check(templ) || PyTuple_Size(templ) < 16) {
      PyErr_SetString(PyExc_RuntimeError, "invalid DiffKV launch template");
      return nullptr;
    }
    const Py_ssize_t count = PyTuple_Size(templ);
    PyObject* call = PyTuple_New(count);
    if (!call) return nullptr;
    for (Py_ssize_t i = 0; i < count; ++i) {
      PyObject* value = PyTuple_GET_ITEM(templ, i);
      Py_INCREF(value);
      PyTuple_SET_ITEM(call, i, value);
    }
    auto replace = [&](Py_ssize_t index, PyObject* value) {
      Py_DECREF(PyTuple_GET_ITEM(call, index));
      PyTuple_SET_ITEM(call, index, value);
    };
    replace(3, PyLong_FromVoidPtr(stream));
    void* ptrs[] = {THPVariable_Unpack(pq).data_ptr(),
                    THPVariable_Unpack(pk).data_ptr(),
                    THPVariable_Unpack(pv).data_ptr(),
                    THPVariable_Unpack(pl).data_ptr(),
                    THPVariable_Unpack(pt).data_ptr(), output.data_ptr()};
    for (int i = 0; i < 6; ++i) replace(9 + i, PyLong_FromVoidPtr(ptrs[i]));
    replace(15, PyFloat_FromDouble(scale));
    PyObject* result = PyObject_CallObject(entry->second.first, call);
    Py_DECREF(call);
    if (!result) return nullptr;
    Py_DECREF(result);
    return THPVariable_Wrap(output);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyObject* run_raw(PyObject*, PyObject* args) {
  PyObject *pq, *pk, *pv, *pt, *pl, *pz, *po, *pop, *pmp, *plp;
  PyObject *pfunc, *pname;
  double scale;
  int grid_x, grid_y, grid_z;
  long long workspace_per_block;
  if (!PyArg_ParseTuple(args, "OOOOOOOOOOdiiiOLO", &pq, &pk, &pv, &pt, &pl,
                        &pz, &po, &pop, &pmp, &plp, &scale,
                        &grid_x, &grid_y, &grid_z, &pfunc,
                        &workspace_per_block, &pname)) return nullptr;
  PyObject* tensors[] = {pq, pk, pv, pt, pl, pz, po, pop, pmp, plp};
  for (auto* item : tensors) {
    if (!THPVariable_Check(item)) {
      PyErr_SetString(PyExc_TypeError, "DiffKV Raw launch expects tensors");
      return nullptr;
    }
  }
  void* func = PyLong_AsVoidPtr(pfunc);
  const char* name = PyUnicode_AsUTF8(pname);
  if (PyErr_Occurred()) return nullptr;
  try {
    const auto& q = THPVariable_Unpack(pq);
    c10::DeviceGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.device().index()).stream(false);
    const uint32_t block_num = static_cast<uint32_t>(grid_x * grid_y * grid_z);
    const auto bytes = workspace_per_block * block_num;
    auto& pool = workspaces[{q.device().index(), stream}];
    if (pool.empty() || pool.back().numel() < bytes)
      pool.push_back(at::empty({bytes}, q.options().dtype(at::kByte)));
    void* ptrs[10];
    for (int i = 0; i < 10; ++i)
      ptrs[i] = THPVariable_Unpack(tensors[i]).data_ptr();
    void* workspace_ptr = pool.back().data_ptr();
    auto launch_call = [=]() -> rtError_t {
      void* ffts_addr = nullptr;
      uint32_t ffts_len = 0;
      rtError_t ret = rtGetC2cCtrlAddr(reinterpret_cast<uint64_t*>(&ffts_addr), &ffts_len);
      if (ret != RT_ERROR_NONE) return ret;
      struct __attribute__((packed)) Args {
        void* ffts_addr __attribute__((aligned(8)));
        void* sync_block_lock __attribute__((aligned(8)));
        void* workspace_addr __attribute__((aligned(8)));
        void* q __attribute__((aligned(8)));
        void* k __attribute__((aligned(8)));
        void* v __attribute__((aligned(8)));
        void* tables __attribute__((aligned(8)));
        void* lengths __attribute__((aligned(8)));
        void* zeros __attribute__((aligned(8)));
        void* out __attribute__((aligned(8)));
        void* o_part __attribute__((aligned(8)));
        void* m_part __attribute__((aligned(8)));
        void* l_part __attribute__((aligned(8)));
        float scale __attribute__((aligned(4)));
        int32_t grid_x __attribute__((aligned(4)));
        int32_t grid_y __attribute__((aligned(4)));
        int32_t grid_z __attribute__((aligned(4)));
      } packed = {ffts_addr, nullptr, workspace_ptr,
                  ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                  ptrs[6], ptrs[7], ptrs[8], ptrs[9],
                  static_cast<float>(scale), grid_x, grid_y, grid_z};
      return rtKernelLaunch(func, block_num, &packed, sizeof(packed), nullptr, stream);
    };
    at_npu::native::OpCommand cmd;
    cmd.Name(name).SetCustomHandler(launch_call).Run();
    Py_RETURN_NONE;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyMethodDef methods[] = {
    {"run_direct", run_direct, METH_VARARGS, "Launch direct short DiffKV"},
    {"run_cached", run_cached, METH_VARARGS, "Launch cached short DiffKV"},
    {"run_raw", run_raw, METH_VARARGS, "Launch DiffKV Raw kernel"},
    {"register_launch", register_launch, METH_VARARGS, "Register short DiffKV metadata"},
    {nullptr, nullptr, 0, nullptr}};
#define CONCAT_(a, b) a##b
#define CONCAT(a, b) CONCAT_(a, b)
#define STRING_(a) #a
#define STRING(a) STRING_(a)
static PyModuleDef definition = {PyModuleDef_HEAD_INIT,
                                 STRING(TORCH_EXTENSION_NAME), nullptr, -1, methods};
PyMODINIT_FUNC CONCAT(PyInit_, TORCH_EXTENSION_NAME)() {
  return PyModule_Create(&definition);
}
