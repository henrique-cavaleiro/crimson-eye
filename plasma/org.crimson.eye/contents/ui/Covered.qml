import QtQuick
import org.kde.taskmanager as TaskManager

Item {
    function covered() {
        for (let i = 0; i < windows.count; i++) {
            const w = windows.itemAt(i)
            if (w && w.covering) return true
        }
        return false
    }
    TaskManager.VirtualDesktopInfo { id: desktops }
    TaskManager.ActivityInfo { id: activities }
    TaskManager.TasksModel {
        id: tasks
        virtualDesktop: desktops.currentDesktop
        activity: activities.currentActivity
        filterByVirtualDesktop: true
        filterByActivity: true
        groupMode: TaskManager.TasksModel.GroupDisabled
    }
    Repeater {
        id: windows
        model: tasks
        delegate: Item {
            required property var model
            readonly property bool covering: model.IsMinimized !== true
                && (model.IsMaximized === true || model.IsFullScreen === true)
        }
    }
}
