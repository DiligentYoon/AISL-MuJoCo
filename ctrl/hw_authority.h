// Hardware only: polls the motion service (read-only CheckMode) every 0.5 s (IMPL.md §4.5 "Authority thread").
// It never releases or selects a mode; the human does that. Agents never run this code.
#pragma once
#include <functional>
#include <memory>

#include "ctrl/fsm.h"

namespace g1 {
// Starts a detached thread that lives until the process ends; the returned function gives the latest result.
std::function<std::shared_ptr<const AuthorityStatus>()> start_motion_service_check();
}  // namespace g1
