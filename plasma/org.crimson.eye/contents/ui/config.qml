import QtQuick
import QtQuick.Controls as QQC2
import QtQuick.Layouts
import QtQuick.Dialogs
import "profiles.js" as Profiles

ColumnLayout {
    id: page
    property int cfg_Mode
    property string cfg_Custom
    property alias cfg_Effects: fx.checked
    property alias cfg_Autonomous: auton.checked
    property alias cfg_Glitch: glitch.checked
    readonly property var p: Profiles.load(cfg_Mode, cfg_Custom)

    function set(key, value) {
        let all = {}
        try { all = JSON.parse(cfg_Custom || "{}") } catch (e) {}
        all[cfg_Mode] = Object.assign(all[cfg_Mode] || {}, { [key]: value })
        cfg_Custom = JSON.stringify(all)
    }

    GridLayout {
        columns: 2
        QQC2.Label { text: "Personality" }
        QQC2.ComboBox { model: ["Horror", "Cyber", "Companion", "Eldritch"]; currentIndex: page.cfg_Mode; onActivated: i => page.cfg_Mode = i }
        Repeater {
            model: 3
            delegate: QQC2.Label { required property int index; text: ["Iris design", "Pupil shape", "Base mood"][index]; Layout.row: index + 1; Layout.column: 0 }
        }
        QQC2.ComboBox { Layout.row: 1; Layout.column: 1; currentIndex: page.p.irisStyle; onActivated: i => page.set("irisStyle", i)
            model: ["Natural", "Bloodfire", "Fractured", "Circuit", "Crystal", "Soft radial", "Starburst", "Spiral", "Void"] }
        QQC2.ComboBox { Layout.row: 2; Layout.column: 1; currentIndex: page.p.pupilStyle; onActivated: i => page.set("pupilStyle", i)
            model: ["Round", "Vertical slit", "Horizontal slit", "Star", "Diamond", "Cross"] }
        QQC2.ComboBox { Layout.row: 3; Layout.column: 1; currentIndex: page.p.mood; onActivated: i => page.set("mood", i)
            model: ["Calm", "Curious", "Angry", "Scared", "Unstable"] }
    }
    QQC2.CheckBox { text: "Allow automatic mood changes"; checked: page.p.autoMood; onClicked: page.set("autoMood", checked) }
    QQC2.CheckBox { id: auton; text: "Autonomous eye movement" }
    QQC2.CheckBox { id: fx; text: "Automatic special effects" }
    QQC2.CheckBox { id: glitch; text: "Glitch effects" }

    RowLayout {
        Repeater {
            model: [["inner", "Inner iris"], ["outer", "Outer iris"], ["sclera", "Sclera"], ["base", "Base colour"]]
            delegate: QQC2.Button {
                required property var modelData
                text: modelData[1]
                onClicked: { picker.selectedColor = page.p[modelData[0]]; picker.key = modelData[0]; picker.open() }
                Rectangle { anchors { left: parent.left; right: parent.right; bottom: parent.bottom } height: 4; color: page.p[parent.modelData[0]] }
            }
        }
    }
    ColorDialog { id: picker; property string key; onAccepted: page.set(key, selectedColor.toString()) }

    GridLayout {
        columns: 3
        Repeater {
            model: [["iris", "Iris size", 0.7, 1.6], ["pupil", "Pupil size", 0.6, 1.6], ["veins", "Vein visibility", 0, 2], ["vpulse", "Vein pulsing", 0, 2],
                ["spread", "Vein spread", 0, 2], ["vglow", "Vein glow", 0, 2], ["glow", "Iris glow", 0, 2], ["rings", "Ring detail", 0, 2],
                ["fibres", "Radial fibres", 0, 2], ["complexity", "Pattern complexity", 0.5, 2], ["rotation", "Iris rotation", 0, 2],
                ["drift", "Pattern drift", 0, 2], ["glowpulse", "Glow pulsing", 0, 2], ["blink", "Blink frequency", 0, 2],
                ["activity", "Autonomous activity", 0, 2], ["gaze", "Gaze response", 0, 2], ["react", "Pupil reactivity", 0, 2],
                ["fxint", "Effect intensity", 0, 2], ["fxfreq", "Effect frequency", 0, 2]]
            delegate: RowLayout {
                required property var modelData
                Layout.columnSpan: 3
                QQC2.Label { text: modelData[1]; Layout.preferredWidth: 150 }
                QQC2.Slider { id: sl; from: modelData[2]; to: modelData[3]; value: page.p[modelData[0]]; onMoved: page.set(modelData[0], value) }
                QQC2.Label { text: sl.value.toFixed(2) }
            }
        }
    }
    QQC2.Button { text: "Reset this personality"; onClicked: { let all = JSON.parse(page.cfg_Custom || "{}"); delete all[page.cfg_Mode]; page.cfg_Custom = JSON.stringify(all) } }
}
