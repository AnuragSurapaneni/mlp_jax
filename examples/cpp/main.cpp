// CPU inference only: the deployed executable has no Python or JAX dependency.
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>
#include <vtkCellData.h>
#include <vtkCell.h>
#include <vtkDataArray.h>
#include <vtkDoubleArray.h>
#include <vtkFloatArray.h>
#include <vtkIdList.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLDataElement.h>
#include <vtkXMLPUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridWriter.h>
#include <vtkXMLUtilities.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

json read_json(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read " + path.string());
    return json::parse(file);
}

vtkSmartPointer<vtkUnstructuredGrid> read_mesh(const fs::path& path) {
    if (!fs::is_regular_file(path)) throw std::runtime_error("Missing mesh " + path.string());
    auto mesh = vtkSmartPointer<vtkUnstructuredGrid>::New();
    if (path.extension() == ".pvtu") {
        vtkNew<vtkXMLPUnstructuredGridReader> reader;
        reader->SetFileName(path.string().c_str());
        reader->Update();
        if (reader->GetErrorCode()) throw std::runtime_error("PVTU read failed");
        mesh->DeepCopy(reader->GetOutput());
    } else if (path.extension() == ".vtu") {
        vtkNew<vtkXMLUnstructuredGridReader> reader;
        reader->SetFileName(path.string().c_str());
        reader->Update();
        if (reader->GetErrorCode()) throw std::runtime_error("VTU read failed");
        mesh->DeepCopy(reader->GetOutput());
    } else throw std::runtime_error("Expected VTU or PVTU mesh");
    if (!mesh->GetNumberOfPoints()) throw std::runtime_error("Empty mesh");
    return mesh;
}

void check_mesh(vtkUnstructuredGrid* mesh, vtkUnstructuredGrid* reference) {
    if (mesh->GetNumberOfPoints() != reference->GetNumberOfPoints() ||
        mesh->GetNumberOfCells() != reference->GetNumberOfCells())
        throw std::runtime_error("Mesh size mismatch");
    for (vtkIdType i = 0; i < mesh->GetNumberOfPoints(); ++i) {
        double a[3], b[3];
        mesh->GetPoint(i, a);
        reference->GetPoint(i, b);
        for (int k = 0; k < 3; ++k)
            if (!std::isfinite(a[k]) || a[k] != b[k])
                throw std::runtime_error("Mesh geometry/point ordering mismatch");
    }
    vtkNew<vtkIdList> a;
    vtkNew<vtkIdList> b;
    for (vtkIdType i = 0; i < mesh->GetNumberOfCells(); ++i) {
        if (mesh->GetCellType(i) != reference->GetCellType(i))
            throw std::runtime_error("Mesh cell type mismatch");
        mesh->GetCellPoints(i, a);
        reference->GetCellPoints(i, b);
        if (a->GetNumberOfIds() != b->GetNumberOfIds())
            throw std::runtime_error("Mesh topology mismatch");
        for (vtkIdType j = 0; j < a->GetNumberOfIds(); ++j)
            if (a->GetId(j) != b->GetId(j)) throw std::runtime_error("Mesh connectivity/order mismatch");
        if (mesh->GetCellType(i) == VTK_POLYHEDRON) {
            auto left = mesh->GetCell(i);
            auto right = reference->GetCell(i);
            if (left->GetNumberOfFaces() != right->GetNumberOfFaces())
                throw std::runtime_error("Mesh polyhedron face count mismatch");
            for (int f = 0; f < left->GetNumberOfFaces(); ++f) {
                auto lf = left->GetFace(f);
                auto rf = right->GetFace(f);
                if (lf->GetNumberOfPoints() != rf->GetNumberOfPoints())
                    throw std::runtime_error("Mesh polyhedron face topology mismatch");
                for (vtkIdType k = 0; k < lf->GetNumberOfPoints(); ++k)
                    if (lf->GetPointId(k) != rf->GetPointId(k))
                        throw std::runtime_error("Mesh polyhedron face ordering mismatch");
            }
        }
    }
}

struct Snapshot { fs::path path; double time; };

std::vector<Snapshot> snapshots(const fs::path& source) {
    if (source.extension() != ".pvd") return {{fs::canonical(source), 0.0}};
    auto root = vtkSmartPointer<vtkXMLDataElement>::Take(
        vtkXMLUtilities::ReadElementFromFile(source.string().c_str()));
    if (!root || !root->GetAttribute("type") || std::string(root->GetAttribute("type")) != "Collection")
        throw std::runtime_error("Expected a PVD Collection");
    auto collection = root->FindNestedElementWithName("Collection");
    if (!collection) throw std::runtime_error("Missing PVD Collection");
    std::vector<Snapshot> entries;
    std::set<double> times;
    std::set<std::string> paths;
    for (int i = 0; i < collection->GetNumberOfNestedElements(); ++i) {
        auto item = collection->GetNestedElement(i);
        if (std::string(item->GetName()) != "DataSet") continue;
        auto part = item->GetAttribute("part");
        auto group = item->GetAttribute("group");
        if ((part && std::string(part) != "0") || (group && std::string(group) != ""))
            throw std::runtime_error("Use one PVTU per timestep for multipart PVD");
        double time;
        if (!item->GetScalarAttribute("timestep", time) || !std::isfinite(time) ||
            !item->GetAttribute("file")) throw std::runtime_error("Invalid PVD timestep/file");
        auto path = fs::canonical(source.parent_path() / item->GetAttribute("file"));
        if (!times.insert(time).second || !paths.insert(path.string()).second)
            throw std::runtime_error("PVD requires unique times and paths");
        entries.push_back({path, time});
    }
    if (entries.empty()) throw std::runtime_error("Empty PVD collection");
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {return a.time < b.time;});
    return entries;
}

template<class T>
void flatten(const json& value, const std::vector<int64_t>& shape, size_t depth, std::vector<T>& out) {
    if (depth == shape.size()) {
        if (!value.is_number()) throw std::runtime_error("Inputs must be numeric");
        double number = value.get<double>();
        T cast = static_cast<T>(number);
        if (!std::isfinite(number) || !std::isfinite(cast)) throw std::runtime_error("Nonfinite input");
        out.push_back(cast);
    } else {
        if (!value.is_array() || value.size() != static_cast<size_t>(shape[depth]))
            throw std::runtime_error("Input tensor shape mismatch");
        for (const auto& child : value) flatten<T>(child, shape, depth + 1, out);
    }
}

template<class T>
std::vector<T> infer(Ort::Session& session, std::vector<T>& inputs,
                     const std::vector<int64_t>& shape, const json& manifest) {
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<T>(memory, inputs.data(), inputs.size(), shape.data(), shape.size());
    const char* input_names[] = {"inputs"};
    const char* output_names[] = {"fields"};
    auto result = session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
    auto expected = manifest.at("sample_shape").get<std::vector<int64_t>>();
    expected.insert(expected.begin(), shape[0]);
    if (result[0].GetTensorTypeAndShapeInfo().GetShape() != expected)
        throw std::runtime_error("Output shape mismatch");
    auto size = result[0].GetTensorTypeAndShapeInfo().GetElementCount();
    auto data = result[0].template GetTensorData<T>();
    std::vector<T> output(data, data + size);
    for (auto value : output) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite prediction");
    return output;
}

template<class T>
void check_parity(Ort::Session& session, const fs::path& package, const json& manifest) {
    auto fixture = read_json(package / "parity.json");
    auto shape = manifest.at("input_shape").get<std::vector<int64_t>>();
    shape.insert(shape.begin(), fixture.at("inputs").size());
    std::vector<T> inputs;
    flatten<T>(fixture.at("inputs"), shape, 0, inputs);
    auto output = infer<T>(session, inputs, shape, manifest);
    auto output_shape = manifest.at("sample_shape").get<std::vector<int64_t>>();
    output_shape.insert(output_shape.begin(), shape[0]);
    std::vector<T> expected;
    flatten<T>(fixture.at("expected"), output_shape, 0, expected);
    double atol = manifest.at("tolerances").at("atol"), rtol = manifest.at("tolerances").at("rtol");
    double max_error = 0;
    for (size_t i = 0; i < output.size(); ++i) {
        double error = std::abs(static_cast<double>(output[i]) - expected[i]);
        max_error = std::max(error, max_error);
        if (error > atol + rtol * std::abs(static_cast<double>(expected[i])))
            throw std::runtime_error("C++ parity failed at output " + std::to_string(i));
    }
    std::cout << "C++ parity passed; max absolute error=" << max_error << '\n';
}

template<class T>
std::vector<T> extract_observations(vtkUnstructuredGrid* mesh, const json& manifest) {
    auto sensors = manifest.at("sensor_ids").get<std::vector<vtkIdType>>();
    auto counts = manifest.at("component_counts").get<std::vector<int>>();
    bool point = manifest.at("association") == "point";
    vtkFieldData* data = point ? static_cast<vtkFieldData*>(mesh->GetPointData()) :
                                static_cast<vtkFieldData*>(mesh->GetCellData());
    auto entries = point ? mesh->GetNumberOfPoints() : mesh->GetNumberOfCells();
    std::vector<T> values;
    for (auto id : sensors) {
        if (id < 0 || id >= entries) throw std::runtime_error("Sensor ID out of range");
        for (size_t f = 0; f < counts.size(); ++f) {
            const auto& field = manifest.at("fields").at(f);
            auto array = data->GetArray(field.at("name").get<std::string>().c_str());
            if (!array || array->GetNumberOfTuples() != entries)
                throw std::runtime_error("Missing or malformed observed field");
            if (field.at("components").is_null() && array->GetNumberOfComponents() != counts[f])
                throw std::runtime_error("Observed field component count mismatch");
            for (int c = 0; c < counts[f]; ++c) {
                int component = field.at("components").is_null() ? c : field.at("components").at(c).get<int>();
                if (component < 0 || component >= array->GetNumberOfComponents())
                    throw std::runtime_error("Observed component out of range");
                T value = static_cast<T>(array->GetComponent(id, component));
                if (!std::isfinite(value)) throw std::runtime_error("Nonfinite observation");
                values.push_back(value);
            }
        }
    }
    return values;
}

template<class T>
void write_outputs(const fs::path& directory, vtkUnstructuredGrid* reference, const json& manifest,
                   const std::vector<T>& values, const std::vector<double>& times, bool overwrite) {
    auto counts = manifest.at("component_counts").get<std::vector<int>>();
    auto sample_shape = manifest.at("sample_shape").get<std::vector<int64_t>>();
    size_t entries = sample_shape.at(0), channels = sample_shape.at(1);
    std::vector<fs::path> paths;
    for (size_t i = 0; i < times.size(); ++i) {
        std::string number = std::to_string(i);
        paths.push_back(directory / ("prediction_" + std::string(6 > number.size() ? 6 - number.size() : 0, '0') + number + ".vtu"));
    }
    if (!overwrite) {
        if (fs::exists(directory / "predictions.pvd")) throw std::runtime_error("Output exists; use --overwrite");
        for (const auto& path : paths)
            if (fs::exists(path)) throw std::runtime_error("Output exists; use --overwrite");
    }
    fs::create_directories(directory);
    for (size_t i = 0; i < times.size(); ++i) {
        vtkNew<vtkUnstructuredGrid> mesh;
        mesh->DeepCopy(reference);
        mesh->GetPointData()->Initialize();
        mesh->GetCellData()->Initialize();
        vtkFieldData* data = manifest.at("association") == "point" ?
            static_cast<vtkFieldData*>(mesh->GetPointData()) : static_cast<vtkFieldData*>(mesh->GetCellData());
        size_t offset = 0;
        for (size_t f = 0; f < counts.size(); ++f) {
            vtkSmartPointer<vtkDataArray> array;
            if constexpr (std::is_same_v<T, float>) array = vtkSmartPointer<vtkFloatArray>::New();
            else array = vtkSmartPointer<vtkDoubleArray>::New();
            array->SetName(manifest.at("fields").at(f).at("name").get<std::string>().c_str());
            array->SetNumberOfComponents(counts[f]);
            array->SetNumberOfTuples(entries);
            for (size_t row = 0; row < entries; ++row)
                for (int c = 0; c < counts[f]; ++c)
                    array->SetComponent(row, c, values[(i * entries + row) * channels + offset + c]);
            data->AddArray(array);
            offset += counts[f];
        }
        vtkNew<vtkXMLUnstructuredGridWriter> writer;
        writer->SetFileName(paths[i].string().c_str());
        writer->SetInputData(mesh);
        if (!writer->Write()) throw std::runtime_error("Failed writing prediction");
    }
    std::ofstream pvd(directory / "predictions.pvd");
    pvd.precision(17);
    pvd << "<?xml version=\"1.0\"?><VTKFile type=\"Collection\" version=\"0.1\"><Collection>\n";
    for (size_t i = 0; i < paths.size(); ++i)
        pvd << "<DataSet timestep=\"" << times[i] << "\" part=\"0\" file=\"" << paths[i].filename().string() << "\"/>\n";
    pvd << "</Collection></VTKFile>\n";
    if (!pvd) throw std::runtime_error("Failed writing PVD");
}

struct Options {
    fs::path package, inputs, source, parameters, output;
    bool check = false, overwrite = false;
};

template<class T>
void run(const Options& options, const json& manifest) {
    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "mlp_jax");
    Ort::SessionOptions configuration;
    configuration.SetIntraOpNumThreads(1);
    Ort::Session session(environment, (options.package / "model.onnx").string().c_str(), configuration);
    if (options.check) {check_parity<T>(session, options.package, manifest); return;}
    if (options.output.empty() || (options.inputs.empty() == options.source.empty()))
        throw std::runtime_error("Specify --output and exactly one of --inputs or --vtk");
    auto reference = read_mesh(options.package / "mesh.vtu");
    std::vector<T> inputs;
    std::vector<double> times;
    if (!options.inputs.empty()) {
        if (!options.parameters.empty()) throw std::runtime_error("--parameters requires --vtk");
        auto document = read_json(options.inputs);
        const auto& rows = document.at("inputs");
        auto shape = manifest.at("input_shape").get<std::vector<int64_t>>();
        shape.insert(shape.begin(), rows.size());
        flatten<T>(rows, shape, 0, inputs);
        if (document.contains("times")) times = document.at("times").get<std::vector<double>>();
        else for (size_t i = 0; i < rows.size(); ++i) times.push_back(static_cast<double>(i));
        if (times.size() != rows.size()) throw std::runtime_error("One time per input required");
    } else {
        auto entries = snapshots(options.source);
        json parameters;
        bool sparse = manifest.at("kind") == "sparse_pod";
        if (!sparse) {
            if (options.parameters.empty()) throw std::runtime_error("Parameter POD requires --parameters table");
            parameters = read_json(options.parameters);
            if (!parameters.is_object() || parameters.size() != entries.size())
                throw std::runtime_error("Parameter table must match snapshot IDs exactly");
        } else if (!options.parameters.empty()) throw std::runtime_error("Sparse POD accepts observations, not parameters");
        for (const auto& entry : entries) {
            auto mesh = read_mesh(entry.path);
            check_mesh(mesh, reference);
            if (sparse) {
                auto observed = extract_observations<T>(mesh, manifest);
                inputs.insert(inputs.end(), observed.begin(), observed.end());
            } else {
                const auto& row = parameters.at(entry.path.string());
                for (const auto& name : manifest.at("input_names")) {
                    const auto& value = row.at(name.get<std::string>());
                    if (!value.is_number()) throw std::runtime_error("Physical parameters must be numeric");
                    inputs.push_back(value.get<T>());
                }
            }
            times.push_back(entry.time);
        }
    }
    if (times.empty()) throw std::runtime_error("Empty inference batch");
    for (auto time : times) if (!std::isfinite(time)) throw std::runtime_error("Nonfinite time");
    if (std::set<double>(times.begin(), times.end()).size() != times.size())
        throw std::runtime_error("Output times must be unique");
    for (auto value : inputs) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite input");
    auto shape = manifest.at("input_shape").get<std::vector<int64_t>>();
    shape.insert(shape.begin(), times.size());
    auto output = infer<T>(session, inputs, shape, manifest);
    write_outputs(options.output, reference, manifest, output, times, options.overwrite);
    std::cout << "Wrote " << times.size() << " predictions to " << options.output << '\n';
}

int main(int argc, char** argv) {
    try {
        if (argc < 3) throw std::runtime_error(
            "Usage: vtk_infer PACKAGE --check | (--inputs JSON | --vtk VTU/PVTU/PVD [--parameters JSON]) --output DIR [--overwrite]");
        Options options;
        options.package = argv[1];
        for (int i = 2; i < argc; ++i) {
            std::string flag = argv[i];
            if (flag == "--check") options.check = true;
            else if (flag == "--overwrite") options.overwrite = true;
            else {
                if (i + 1 >= argc) throw std::runtime_error("Missing option value");
                fs::path value = argv[++i];
                if (flag == "--inputs") options.inputs = value;
                else if (flag == "--vtk") options.source = value;
                else if (flag == "--parameters") options.parameters = value;
                else if (flag == "--output") options.output = value;
                else throw std::runtime_error("Unknown option " + flag);
            }
        }
        auto manifest = read_json(options.package / "manifest.json");
        if (manifest.at("version") != 1 || manifest.at("ordering") != "C" ||
            (manifest.at("kind") != "sparse_pod" && manifest.at("kind") != "parameter_pod"))
            throw std::runtime_error("Unsupported deployment manifest");
        if (manifest.at("dtype") == "float32") run<float>(options, manifest);
        else if (manifest.at("dtype") == "float64") run<double>(options, manifest);
        else throw std::runtime_error("Unsupported dtype");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
