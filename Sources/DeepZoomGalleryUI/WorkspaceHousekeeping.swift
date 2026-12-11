import Foundation
import os

/// Frees per-job scratch space. Jobs never resume across launches, so the canvases, checkpoints
/// and imported handoff copies that an earlier process left behind are dead weight (hundreds of
/// megabytes per photo) that would otherwise pile up until new jobs fail the free-space check.
enum WorkspaceHousekeeping {
    private static let didSweep = OSAllocatedUnfairLock(initialState: false)

    /// Empties each directory once per process. Every directory is first renamed aside, so it is
    /// immediately ready for reuse, and the old contents are deleted off the main thread.
    static func sweepOnceAtLaunch(_ directories: [URL]) {
        let isFirst = didSweep.withLock { done -> Bool in
            defer { done = true }
            return !done
        }
        guard isFirst else { return }
        let fileManager = FileManager.default
        var retired: [URL] = []
        for directory in directories {
            let parent = directory.deletingLastPathComponent()
            let prefix = ".\(directory.lastPathComponent)-stale-"
            // Left over from a process that ended mid-delete.
            if let siblings = try? fileManager.contentsOfDirectory(at: parent, includingPropertiesForKeys: nil) {
                retired += siblings.filter { $0.lastPathComponent.hasPrefix(prefix) }
            }
            guard fileManager.fileExists(atPath: directory.path) else { continue }
            let aside = parent.appendingPathComponent(prefix + UUID().uuidString, isDirectory: true)
            if (try? fileManager.moveItem(at: directory, to: aside)) != nil {
                retired.append(aside)
            }
        }
        guard !retired.isEmpty else { return }
        let doomed = retired
        DispatchQueue.global(qos: .utility).async {
            for url in doomed { try? FileManager.default.removeItem(at: url) }
        }
    }

    /// Deletes the scratch files of one finished job. Its canvases may still be mapped for the
    /// viewer and later exports; unlinking a mapped file keeps the mapping valid until it closes.
    static func removeJobFiles(in directory: URL, jobID: UUID) {
        let token = jobID.uuidString
        guard let entries = try? FileManager.default.contentsOfDirectory(at: directory,
            includingPropertiesForKeys: nil) else { return }
        for entry in entries where entry.lastPathComponent.contains(token) {
            try? FileManager.default.removeItem(at: entry)
        }
    }
}
