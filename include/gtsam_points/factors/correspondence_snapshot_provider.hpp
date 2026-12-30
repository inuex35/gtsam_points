// SPDX-License-Identifier: MIT
#pragma once

#include <gtsam/nonlinear/NonlinearFactor.h>
#include <stdexcept>

namespace gtsam_points {

/** Common interface for matching factors that can construct immutable correspondence snapshots. */
class CorrespondenceSnapshotProvider {
public:
  virtual ~CorrespondenceSnapshotProvider() = default;
  virtual bool supports_correspondence_snapshot() const { return false; }
  virtual gtsam::NonlinearFactor::shared_ptr create_correspondence_snapshot(const gtsam::Values&) const {
    throw std::logic_error("Matching factor does not support immutable correspondence snapshots");
  }
};

}  // namespace gtsam_points
