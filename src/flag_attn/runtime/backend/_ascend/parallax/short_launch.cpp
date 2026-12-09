// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <Python.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/autograd/python_variable.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>
#include <cmath>
#include <map>
#include <tuple>

static PyObject *run_standard(PyObject*, PyObject *args) {
  PyObject *pq,*pr,*pk,*pv,*launcher,*launch_template;
  double scale;
  if (!PyArg_ParseTuple(args, "OOOOdOO", &pq,&pr,&pk,&pv,&scale,&launcher,&launch_template)) return nullptr;
  if (!PyTuple_Check(launch_template) || PyTuple_Size(launch_template)<15) { PyErr_SetString(PyExc_TypeError,"invalid launch template");return nullptr; }
  try {
    if (!(THPVariable_Check(pq) && THPVariable_Check(pr) && THPVariable_Check(pk) && THPVariable_Check(pv))) Py_RETURN_NONE;
    auto q=THPVariable_Unpack(pq), r=THPVariable_Unpack(pr), k=THPVariable_Unpack(pk), v=THPVariable_Unpack(pv);
    if (!(q.dim()==4 && r.sizes()==q.sizes() && k.dim()==4 && v.sizes()==k.sizes())) Py_RETURN_NONE;
    const auto B=q.size(0),T=q.size(1),HQ=q.size(2),D=q.size(3),H=k.size(2);
    if (!(B>0 && T>0 && T<=128 && HQ>0 && H>0 && HQ%H==0 && D>=16 && D<=128)) Py_RETURN_NONE;
    if (!(k.size(0)==B && k.size(1)==T && k.size(3)==D)) Py_RETURN_NONE;
    if (!(q.scalar_type()==at::kBFloat16 || q.scalar_type()==at::kHalf)) Py_RETURN_NONE;
    if (!(q.device().type()==c10::DeviceType::PrivateUse1 && r.device()==q.device() && k.device()==q.device() && v.device()==q.device())) Py_RETURN_NONE;
    if (!(r.scalar_type()==q.scalar_type() && k.scalar_type()==q.scalar_type() && v.scalar_type()==q.scalar_type())) Py_RETURN_NONE;
    c10::DeviceGuard guard(q.device());
    q=q.contiguous();r=r.contiguous();k=k.contiguous();v=v.contiguous();
    if ((reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(r.data_ptr()) |
         reinterpret_cast<uintptr_t>(k.data_ptr()) | reinterpret_cast<uintptr_t>(v.data_ptr())) & 15) Py_RETURN_NONE;
    auto output=at::empty(q.sizes(),q.options());
    auto stream=c10_npu::getCurrentNPUStream(q.device().index()).stream(false);
    const auto count=PyTuple_Size(launch_template);
    PyObject *call=PyTuple_New(count);
    if (!call) return nullptr;
    for (Py_ssize_t i=0;i<count;++i) { PyObject* value=PyTuple_GET_ITEM(launch_template,i);Py_INCREF(value);PyTuple_SET_ITEM(call,i,value); }
    auto replace=[&](Py_ssize_t i,PyObject *value){Py_DECREF(PyTuple_GET_ITEM(call,i));PyTuple_SET_ITEM(call,i,value);};
    replace(3,PyLong_FromVoidPtr(stream));
    void *ptrs[]={q.data_ptr(),r.data_ptr(),k.data_ptr(),v.data_ptr(),output.data_ptr()};
    for (int i=0;i<5;++i)replace(9+i,PyLong_FromVoidPtr(ptrs[i]));
    replace(14,PyFloat_FromDouble(scale*1.4426950216));
    PyObject *result=PyObject_CallObject(launcher,call);Py_DECREF(call);
    if (!result) return nullptr;
    Py_DECREF(result);
    return THPVariable_Wrap(output);
  } catch (const std::exception &e) {
    PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;
  }
}
using CacheKey = std::tuple<int64_t,int64_t,int64_t,int64_t,int64_t,int,int,double>;
static std::map<CacheKey,std::pair<PyObject*,PyObject*>> prepared;
static bool make_key(PyObject *pq,PyObject *pk,double scale,CacheKey &key) {
  if (!THPVariable_Check(pq) || !THPVariable_Check(pk)) return false;
  const auto &q=THPVariable_Unpack(pq),&k=THPVariable_Unpack(pk);
  if (q.dim()!=4 || k.dim()!=4 || q.size(1)<1 || q.size(1)>128) return false;
  if (q.device().type()!=c10::DeviceType::PrivateUse1 || !std::isfinite(scale)) return false;
  key=CacheKey(q.size(0),q.size(1),q.size(2),k.size(2),q.size(3),int(q.scalar_type()),int(q.device().index()),scale);
  return true;
}
static PyObject *register_launch(PyObject*,PyObject *args) {
  PyObject *q,*k,*launcher,*launch_template;double scale;
  if (!PyArg_ParseTuple(args,"OOdOO",&q,&k,&scale,&launcher,&launch_template)) return nullptr;
  CacheKey key;
  if (!make_key(q,k,scale,key)) Py_RETURN_NONE;
  auto existing=prepared.find(key);
  if (existing!=prepared.end()) {Py_DECREF(existing->second.first);Py_DECREF(existing->second.second);prepared.erase(existing);}
  if (prepared.size()>=64) {
    for (auto &entry:prepared) {Py_DECREF(entry.second.first);Py_DECREF(entry.second.second);}
    prepared.clear();
  }
  Py_INCREF(launcher);Py_INCREF(launch_template);prepared.emplace(key,std::make_pair(launcher,launch_template));
  Py_RETURN_NONE;
}
static PyObject *run_cached(PyObject*,PyObject *args) {
  PyObject *q,*r,*k,*v;double scale;
  if (!PyArg_ParseTuple(args,"OOOOd",&q,&r,&k,&v,&scale)) return nullptr;
  CacheKey key;
  if (!make_key(q,k,scale,key)) Py_RETURN_NONE;
  auto entry=prepared.find(key);
  if (entry==prepared.end()) Py_RETURN_NONE;
  PyObject *call=PyTuple_New(7);
  if (!call) return nullptr;
  PyObject* fields[]={q,r,k,v,PyTuple_GET_ITEM(args,4),entry->second.first,entry->second.second};
  for(int i=0;i<7;++i){Py_INCREF(fields[i]);PyTuple_SET_ITEM(call,i,fields[i]);}
  PyObject *result=run_standard(nullptr,call);Py_DECREF(call);return result;
}
static PyMethodDef methods[]={{"run_cached",run_cached,METH_VARARGS,"Run a cached short Parallax launch"},{"register_launch",register_launch,METH_VARARGS,"Register immutable short Parallax launch metadata"},{"run_standard",run_standard,METH_VARARGS,"Submit short Parallax through the compiled Triton launcher"},{nullptr,nullptr,0,nullptr}};
#define CONCAT_(a,b) a##b
#define CONCAT(a,b) CONCAT_(a,b)
#define STRING_(a) #a
#define STRING(a) STRING_(a)
static PyModuleDef definition={PyModuleDef_HEAD_INIT,STRING(TORCH_EXTENSION_NAME),nullptr,-1,methods};
PyMODINIT_FUNC CONCAT(PyInit_,TORCH_EXTENSION_NAME)(){return PyModule_Create(&definition);}
