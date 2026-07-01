// Minimal pybind11 binding around libspatialindex's MVRTree (multi-version
// R-tree). Only the operations the exercise's index interface needs are
// exposed: insert/delete a box with a validity interval, and an
// intersects-with-query that also takes a time interval.
//
// Storage is always in-memory (StorageManager::createNewMemoryStorageManager).

#include <memory>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <spatialindex/SpatialIndex.h>

namespace py = pybind11;
using namespace SpatialIndex;

namespace {

// Collects the ids of all entries visited during a query.
class IdCollectingVisitor : public IVisitor {
public:
    std::vector<int64_t> ids;

    void visitNode(const INode&) override {}

    void visitData(const IData& d) override {
        ids.push_back(static_cast<int64_t>(d.getIdentifier()));
    }

    void visitData(std::vector<const IData*>& v) override {
        for (const IData* d : v) {
            ids.push_back(static_cast<int64_t>(d->getIdentifier()));
        }
    }
};

}  // namespace

class MVRTreeHandle {
public:
    // libspatialindex rejects IndexCapacity/LeafCapacity below 10
    // ("must be Tools::VT_ULONG and >= 10"), so we enforce that floor here
    // rather than letting the C++ exception surface as an opaque failure.
    static constexpr uint32_t kMinCapacity = 10;

    MVRTreeHandle(uint32_t dimension, uint32_t capacity)
        : m_dimension(dimension) {
        if (capacity < kMinCapacity) {
            capacity = kMinCapacity;
        }
        m_storage.reset(StorageManager::createNewMemoryStorageManager());
        id_type indexIdentifier;
        m_tree.reset(MVRTree::createNewMVRTree(
            /*storeManager=*/*m_storage,
            /*fillFactor=*/0.7,
            /*indexCapacity=*/capacity,
            /*leafCapacity=*/capacity,
            /*dimension=*/m_dimension,
            /*rtreeVariant=*/MVRTree::RV_RSTAR,
            /*indexIdentifier=*/indexIdentifier));
    }

    // Inserts a version of `id` that becomes valid at time `t` and remains
    // valid indefinitely until a matching remove() call closes it off (or
    // forever, if remove() is never called) -- this is libspatialindex's
    // actual MVRTree semantics: insertData/deleteData each take a single
    // instant, not an upfront [start, end) range.
    void insert(int64_t id, const std::vector<double>& low, const std::vector<double>& high, double t) {
        checkDimension(low);
        checkDimension(high);
        TimeRegion region(low.data(), high.data(), t, t, m_dimension);
        m_tree->insertData(/*data=*/0, /*context=*/nullptr, /*region=*/region, /*id=*/static_cast<id_type>(id));
    }

    // Closes off the version of `id` opened by a matching insert(), as of
    // time `t`: the entry remains visible to queries strictly before `t`,
    // and disappears from queries at `t` or later. `low`/`high` must match
    // the box given to insert() -- libspatialindex locates the entry to
    // delete by box+id, not by id alone.
    bool remove(int64_t id, const std::vector<double>& low, const std::vector<double>& high, double t) {
        checkDimension(low);
        checkDimension(high);
        TimeRegion region(low.data(), high.data(), t, t, m_dimension);
        return m_tree->deleteData(/*region=*/region, /*id=*/static_cast<id_type>(id));
    }

    // Returns the ids of all entries whose box intersects [low, high] and
    // whose validity window overlaps [tStart, tEnd]. tStart == tEnd answers
    // a single-instant query.
    std::vector<int64_t> intersects(const std::vector<double>& low, const std::vector<double>& high,
                                     double tStart, double tEnd) const {
        checkDimension(low);
        checkDimension(high);
        TimeRegion region(low.data(), high.data(), tStart, tEnd, m_dimension);
        IdCollectingVisitor visitor;
        m_tree->intersectsWithQuery(/*region=*/region, /*visitor=*/visitor);
        return visitor.ids;
    }

private:
    void checkDimension(const std::vector<double>& coords) const {
        if (coords.size() != m_dimension) {
            throw std::invalid_argument("coordinate vector does not match index dimension");
        }
    }

    uint32_t m_dimension;
    std::unique_ptr<IStorageManager> m_storage;
    std::unique_ptr<ISpatialIndex> m_tree;
};

PYBIND11_MODULE(_mvrtree, m) {
    m.doc() = "Minimal in-memory bindings for libspatialindex's MVRTree (multi-version R-tree).";

    // Tools::Exception (and its subclasses, e.g. IllegalArgumentException)
    // does not derive from std::exception, so pybind11's default translator
    // can't see it and reports an opaque "unknown exception". Translate it
    // ourselves into a RuntimeError with the real message.
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (Tools::Exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what().c_str());
        }
    });

    py::class_<MVRTreeHandle>(m, "MVRTreeHandle",
        "An in-memory MVRTree (multi-version R-tree) over n-dimensional boxes,\n"
        "backed by libspatialindex. Each entry is a box (`low`/`high` corners)\n"
        "associated with an integer `id`. Entries are versioned over time via\n"
        "insert()/remove() rather than being given an explicit validity range\n"
        "up front. Storage is purely in-memory (no files are created or read).")
        .def(py::init<uint32_t, uint32_t>(),
             py::arg("dimension"), py::arg("capacity") = MVRTreeHandle::kMinCapacity,
             "Create an empty MVRTree.\n\n"
             "Arguments:\n"
             "    dimension (int): Number of spatial dimensions every box passed to\n"
             "        insert()/remove()/intersects() must have (e.g. 2 for x/y).\n"
             "    capacity (int): Max entries per node before a split (both index and\n"
             "        leaf capacity). Values below 10 are silently raised to 10,\n"
             "        since libspatialindex rejects smaller capacities outright.")
        .def("insert", &MVRTreeHandle::insert,
             py::arg("id"), py::arg("low"), py::arg("high"), py::arg("t"),
             "Insert a new version of `id` valid starting at time `t`.\n\n"
             "The entry remains valid for every later instant until a matching\n"
             "remove() call closes it off; if remove() is never called for this\n"
             "`id`, it stays valid indefinitely. Validity is the *open* interval\n"
             "(t, t_remove) -- the entry is not yet visible to a query made at\n"
             "exactly `t` itself, only at every greater instant.\n\n"
             "Arguments:\n"
             "    id (int): Identifier for this entry. May be reused across separate\n"
             "        insert()/remove() pairs to represent successive versions.\n"
             "    low (list[float]): Box minimum corner, one coordinate per dimension.\n"
             "    high (list[float]): Box maximum corner, one coordinate per dimension.\n"
             "    t (float): The instant this version becomes valid.\n\n"
             "Raises:\n"
             "    ValueError: if `low`/`high` don't match the index's dimension.\n"
             "    RuntimeError: if `t` is older than every time already applied\n"
             "        to this tree (insert/remove order must be non-decreasing).")
        .def("remove", &MVRTreeHandle::remove,
             py::arg("id"), py::arg("low"), py::arg("high"), py::arg("t"),
             "Close off the version of `id` previously opened by insert(), as of time `t`.\n\n"
             "`low`/`high` must exactly match the box passed to the corresponding\n"
             "insert() call. After this call, the entry is no longer visible to a\n"
             "query made at `t` or any later instant, but remains visible for every\n"
             "instant strictly before `t`.\n\n"
             "Arguments:\n"
             "    id (int): Identifier of the entry to close off.\n"
             "    low (list[float]): Box minimum corner, matching the original insert().\n"
             "    high (list[float]): Box maximum corner, matching the original insert().\n"
             "    t (float): The instant this version stops being valid.\n\n"
             "Returns:\n"
             "    True if a matching open entry was found and closed, False otherwise.\n\n"
             "Raises:\n"
             "    ValueError: if `low`/`high` don't match the index's dimension.\n"
             "    RuntimeError: if `t` is older than every time already applied\n"
             "        to this tree (insert/remove order must be non-decreasing).")
        .def("intersects", &MVRTreeHandle::intersects,
             py::arg("low"), py::arg("high"), py::arg("t_start"), py::arg("t_end"),
             "Return the ids of every entry whose box intersects [low, high] and\n"
             "whose validity window overlaps the time interval [t_start, t_end].\n\n"
             "Pass `t_start == t_end` for a single-instant (point-in-time) query.\n\n"
             "Arguments:\n"
             "    low (list[float]): Query box minimum corner, one coordinate per dimension.\n"
             "    high (list[float]): Query box maximum corner, one coordinate per dimension.\n"
             "    t_start (float): Start of the query time interval (inclusive).\n"
             "    t_end (float): End of the query time interval (inclusive).\n\n"
             "Returns:\n"
             "    A list of matching entry ids, in no particular order. An id may\n"
             "    appear more than once if it has multiple overlapping versions.\n\n"
             "Raises:\n"
             "    ValueError: if `low`/`high` don't match the index's dimension.");
}
