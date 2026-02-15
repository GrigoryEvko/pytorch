#include <torch/csrc/inductor/scheduler_graph.h>
#include <torch/csrc/inductor/scheduler_pybind.h>
#include <torch/csrc/utils/pybind.h>

#include <pybind11/stl.h>

namespace torch::inductor {

void initSchedulerGraphBindings(PyObject* module) {
  auto rootModule = py::handle(module).cast<py::module>();
  auto m = rootModule.def_submodule("_inductor_scheduler");

  py::class_<DynBitset>(m, "DynBitset")
      .def(py::init<size_t>(), py::arg("n_bits"))
      .def("set", &DynBitset::set, py::arg("bit"))
      .def("test", &DynBitset::test, py::arg("bit"))
      .def("union_with", &DynBitset::union_with, py::arg("other"))
      .def("subtract", &DynBitset::subtract, py::arg("other"))
      .def("intersects", &DynBitset::intersects, py::arg("other"))
      .def("is_subset_of", &DynBitset::is_subset_of, py::arg("other"))
      .def("any", &DynBitset::any)
      .def("count", &DynBitset::count)
      .def("to_indices", &DynBitset::to_indices)
      .def("num_words", &DynBitset::num_words)
      .def("num_bits", &DynBitset::num_bits);

  py::class_<AncestorIndex>(m, "AncestorIndex")
      .def(py::init<size_t>(), py::arg("n"))
      .def("build", &AncestorIndex::build, py::arg("deps"))
      .def(
          "ancestors_intersect_ops",
          &AncestorIndex::ancestors_intersect_ops,
          py::arg("node_a"),
          py::arg("node_b"))
      .def(
          "ancestors_disjoint_ops",
          &AncestorIndex::ancestors_disjoint_ops,
          py::arg("node_a"),
          py::arg("node_b"))
      .def(
          "fuse_ancestors",
          &AncestorIndex::fuse_ancestors,
          py::arg("node_ids"))
      .def(
          "would_create_cycle",
          &AncestorIndex::would_create_cycle,
          py::arg("ops_a"),
          py::arg("ops_b"),
          py::arg("ancestors_a"),
          py::arg("ancestors_b"),
          py::arg("min_order_a"),
          py::arg("min_order_b"),
          py::arg("fused_ops"),
          py::arg("fused_ancestors"),
          py::arg("fused_max_orders"),
          py::arg("op_to_fused"))
      .def(
          "get_ancestors",
          &AncestorIndex::get_ancestors,
          py::arg("node_id"))
      .def(
          "get_ancestor_bitset",
          &AncestorIndex::get_ancestor_bitset,
          py::arg("node_id"),
          py::return_value_policy::reference_internal)
      .def("size", &AncestorIndex::size);
}

} // namespace torch::inductor
