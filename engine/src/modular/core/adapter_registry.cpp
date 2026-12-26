// The registry of model family adapters. See adapter_registry.hpp.
#include <algorithm>
#include <exception>
#include <utility>

#include "shuntmod/core/adapter_registry.hpp"

namespace shuntmod::core {

AdapterRegistry& AdapterRegistry::instance() {
    static AdapterRegistry registry;    // built on first use, by one thread: safe during static initialisation
    return registry;
}

bool AdapterRegistry::insert_locked(std::shared_ptr<IModelAdapter> adapter, std::string_view expected_family) const {
    if (!adapter) {
        errors_.emplace_back("an adapter registration gave no adapter");
        return false;
    }
    const std::string_view reported = adapter->capabilities().family_id;
    if (!expected_family.empty() && !reported.empty() && reported != expected_family) {
        errors_.push_back("the adapter registered as '" + std::string(expected_family) + "' reports the family '" +
                          std::string(reported) + "'");
        return false;
    }
    std::string family(reported.empty() ? expected_family : reported);
    if (family.empty()) {
        errors_.emplace_back("an adapter was registered without a family id");
        return false;
    }
    const auto at = std::lower_bound(entries_.begin(), entries_.end(), family,
                                     [](const Entry& entry, const std::string& key) { return entry.family < key; });
    if (at != entries_.end() && at->family == family) {
        errors_.push_back("the family '" + family + "' is registered already: the first adapter stays");
        return false;
    }
    entries_.insert(at, Entry{std::move(family), std::move(adapter)});
    return true;
}

void AdapterRegistry::build_pending_locked() const {
    while (!pending_.empty()) {         // a constructor may register more
        std::vector<Pending> batch;
        batch.swap(pending_);
        for (Pending& item : batch) {
            std::shared_ptr<IModelAdapter> adapter;
            try {
                adapter = item.factory();
            } catch (const std::exception& e) {
                errors_.push_back("the adapter" +
                                  (item.expected_family.empty() ? std::string() : " '" + item.expected_family + "'") +
                                  " could not be built: " + e.what());
                continue;
            } catch (...) {
                errors_.push_back("the adapter" +
                                  (item.expected_family.empty() ? std::string() : " '" + item.expected_family + "'") +
                                  " could not be built");
                continue;
            }
            insert_locked(std::move(adapter), item.expected_family);
        }
    }
}

bool AdapterRegistry::register_adapter(std::shared_ptr<IModelAdapter> adapter) {
    const std::lock_guard lock(mutex_);
    return insert_locked(std::move(adapter), {});
}

bool AdapterRegistry::register_adapter(Factory factory, std::string_view expected_family) {
    const std::lock_guard lock(mutex_);
    if (!factory) {
        errors_.emplace_back("an adapter registration gave no factory");
        return false;
    }
    pending_.push_back(Pending{std::move(factory), std::string(expected_family)});
    return true;
}

IModelAdapter* AdapterRegistry::find_by_family(std::string_view family_id) const {
    const std::lock_guard lock(mutex_);
    build_pending_locked();
    for (const Entry& entry : entries_)
        if (entry.family == family_id) return entry.adapter.get();
    return nullptr;
}

std::vector<IModelAdapter*> AdapterRegistry::probe_all(std::string_view gguf_arch, std::string_view model_path) const {
    std::vector<std::shared_ptr<IModelAdapter>> adapters;
    {
        const std::lock_guard lock(mutex_);
        build_pending_locked();
        adapters.reserve(entries_.size());
        for (const Entry& entry : entries_) adapters.push_back(entry.adapter);
    }
    // A probe may open the file: it runs outside the lock.
    std::vector<IModelAdapter*> matches;
    for (const auto& adapter : adapters)
        if (adapter->probe_gguf(gguf_arch, model_path)) matches.push_back(adapter.get());
    return matches;
}

IModelAdapter* AdapterRegistry::probe_model(std::string_view gguf_arch, std::string_view model_path) const {
    const std::vector<IModelAdapter*> matches = probe_all(gguf_arch, model_path);
    return matches.empty() ? nullptr : matches.front();
}

std::vector<std::string> AdapterRegistry::families() const {
    const std::lock_guard lock(mutex_);
    build_pending_locked();
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (const Entry& entry : entries_) names.push_back(entry.family);
    return names;
}

std::size_t AdapterRegistry::size() const {
    const std::lock_guard lock(mutex_);
    build_pending_locked();
    return entries_.size();
}

std::vector<std::string> AdapterRegistry::registration_errors() const {
    const std::lock_guard lock(mutex_);
    build_pending_locked();
    return errors_;
}

bool AdapterRegistry::unregister_adapter(std::string_view family_id) {
    const std::lock_guard lock(mutex_);
    build_pending_locked();
    const auto at = std::find_if(entries_.begin(), entries_.end(),
                                 [&](const Entry& entry) { return entry.family == family_id; });
    if (at == entries_.end()) return false;
    entries_.erase(at);
    return true;
}

void AdapterRegistry::clear() {
    const std::lock_guard lock(mutex_);
    entries_.clear();
    pending_.clear();
    errors_.clear();
}

namespace detail {

AdapterRegistrar::AdapterRegistrar(const char* family_text, AdapterRegistry::Factory factory) {
    // #family of a string literal keeps its quotes: "hy41" and hy41 name the same family.
    std::string_view family = family_text ? family_text : "";
    if (family.size() >= 2 && family.front() == '"' && family.back() == '"') family = family.substr(1, family.size() - 2);
    AdapterRegistry::instance().register_adapter(std::move(factory), family);
}

} // namespace detail

} // namespace shuntmod::core
