// Avatar Cam 3D - web / mobile version.
// Tracks your body, hands and face with MediaPipe (on your device, nothing is
// uploaded) and draws a live 3D cartoon of you that you can spin around.
"use strict";

const MP_VERSION = "1.4.0";
const MP_CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/";
const MODELS = {
  full: MODEL_BASE + "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
  lite: MODEL_BASE + "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
  face: MODEL_BASE + "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
  hand: MODEL_BASE + "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
};

const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
  (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1); // iPadOS

// Quality levels; "auto" steps down while the frame rate is too low.
const LEVELS = [
  { name: "High", dpr: 2, pose: "full", handEvery: 1, faceEvery: 1, seams: true },
  { name: "Medium", dpr: 1.5, pose: "lite", handEvery: 1, faceEvery: 1, seams: true },
  { name: "Low", dpr: 1, pose: "lite", handEvery: 2, faceEvery: 1, seams: true },
  { name: "Potato", dpr: 1, pose: "lite", handEvery: 3, faceEvery: 2, seams: true },
];
const TARGET_FPS = 18;

// Colors are RGB.
const THEMES = [
  { name: "You", auto: true, bg1: [35, 45, 70], bg2: [75, 115, 150], skin: [225, 180, 150], hair: [60, 45, 40],
    shirt: [60, 110, 160], pants: [40, 60, 90], shoes: [50, 45, 45], lips: [200, 110, 110], eye: [120, 80, 40],
    line: [22, 22, 28] },
  { name: "Classic", bg1: [35, 45, 70], bg2: [75, 115, 150], skin: [240, 195, 165], hair: [80, 50, 40],
    shirt: [230, 120, 60], pants: [40, 70, 110], shoes: [40, 40, 40], lips: [210, 100, 100], eye: [40, 90, 140],
    line: [22, 22, 28] },
  { name: "Alien", bg1: [30, 10, 30], bg2: [90, 40, 100], skin: [120, 215, 120], hair: [40, 140, 60],
    shirt: [160, 80, 200], pants: [90, 40, 80], shoes: [30, 30, 30], lips: [60, 120, 60], eye: [240, 200, 30],
    line: [20, 30, 20] },
  { name: "Robot", bg1: [40, 40, 40], bg2: [100, 100, 100], skin: [210, 200, 200], hair: [130, 120, 120],
    shirt: [220, 160, 60], pants: [100, 90, 90], shoes: [60, 50, 50], lips: [90, 80, 80], eye: [0, 200, 255],
    line: [20, 20, 20] },
  { name: "Sunset", bg1: [150, 60, 80], bg2: [255, 170, 120], skin: [230, 180, 150], hair: [30, 30, 30],
    shirt: [200, 60, 90], pants: [50, 50, 70], shoes: [30, 30, 30], lips: [200, 70, 80], eye: [60, 120, 60],
    line: [30, 20, 40] },
];

// Pose landmark indices.
const NOSE = 0, L_EYE = 2, R_EYE = 5, L_SH = 11, R_SH = 12, L_EL = 13, R_EL = 14, L_WR = 15, R_WR = 16;
const L_HIP = 23, R_HIP = 24, L_KN = 25, R_KN = 26, L_AN = 27, R_AN = 28, L_FT = 31, R_FT = 32;
// Face mesh indices.
const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
  148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const EYES = [
  [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
  [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
];
const IRISES = [468, 473];
const LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];
const CHEEKS = [50, 280];
const SKIN_SPOTS = [205, 425, 36, 266, 199, 117, 346];
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

// MediaPipe's canonical face mesh triangles + a label per triangle:
// 0 skin, 1 upper lip, 2 lower lip, 3 eyebrow, 4 hole (eyes / mouth), 5 hair fringe.
const TRIS_B64 = "rQCbAIUA9gAhAAcAfgGOAWoBBwHSAfkANAGfAUQBTgBfAL8AZAGFAQgBfwAiAKIAcAEIAYUBiwCiACIACwEAAC4BJQBIAAAACwAuAQAACwAAAEgAXQHDAV4BeAB5AOcAxAFeAcMB6ADnAHkACwEuAQ0BJQAnAEgALwENAS4BSQBIACcAZQFXAV4BgAB5AHIAFQFeAVcBLwByAHkAXgHEAWUBeQCAAOgAxQFlAcQB6QDoAIAAKwFNASkBRQBDAGgATAEpAU0BZwBoAEMArwCYAIwBrwCrAJgAeQGMAZgAlACYAKsAfQGAAX4BmgCbAJ0AjgF+AYABrQCdAJsAGAFbAUoBMgBlAHYAXAFKAVsBdwB2AGUADQEvAQ4BJwAoAEkAMAEOAS8BSgBJACgACQBQAZcACQCXAGsAUQGXAFABbABrAJcAWAEWAWgBcwCDADAAFwFoARYBMQAwAIMABgGvAaIBIADCANMAqAGiAa8BzADTAMIAMAGYAQ4BSgAoALgAmQEOAZgBuQC4ACgAEAE2AZcBKgC3AFAAnwGXATYBvwBQALcAQgEOAZoBXAC6ACgAmQGaAQ4BuQAoALoAWwHBAVwBdgB3AOUAwgFcAcEB5gDlAHcAsgGwAa4B1gDSANQApgGuAbABygDUANIAOQE6ARIAUwASAFQAEQASADoBEQBUABIAMwF3ATIBTQBMAJIAIwEyAXcBPQCSAEwAAwGDAQQBHQAeAKAAhAEEAYMBoQCgAB4AHgGeAYABOACdAL4AjgGAAZ4BrQC+AJ0AogGoAZYBwgC2AMwATwGWAagBagDMALYAbwGgAWwBigCHAMAAsgFsAaAB1gDAAIcAhwGnAUcBpQBiAMsAZgFHAacBgQDLAGIAKgEtARwBRAA2AEcA+wAcAS0BFQBHADYABAATAQUABAAFAC0AGQEFABMBMwAtAAUA/gB1Af0AGAAXAJAAdgH9AHUBkQCQABcAQAFBATMBWgBNAFsAdwEzAUEBkgBbAE0AGAGpAZsBMgC7AM0AqwGbAakBzwDNALsApQE5AcgAyQDIAFMAEgDIADkBEgBTAMgATwFBAZYBagC2AFsAlQGWAUEBtQBbALYAlQFBAZQBtQC0AFsAQAGUAUEBWgBbALQAEQA6ARAAEQAQAFQAOwEQADoBVQBUABAAqQEKAaoBzQDOACQApwGqAQoBywAkAM4AcQGMAZABjACwAKsAeQGQAYwBlACrALAAhwENAUIBpQBcACcADgFCAQ0BKAAnAFwAoQHRAZ0BwQC9APUA0AGdAdEB9AD1AL0AAQECAYIBGwCfABwAgQGCAQIBngAcAJ8ABAGEAdMBHgD3AKEA0gHTAYQB9gChAPcA+ADIAaMBAwDEAOwAjwGjAcgBrgDsAMQATQEqAUwBaABnAEQAHAFMASoBNgBEAGcAHQEIAKEBNwDBAAgAqAChAQgAqAAIAMEAVAEFAVoBbwB1AB8AwAFaAQUB5AAfAHUAHQGhAbkBNwDdAMEAnQG5AaEBvQDBAN0ARwHMAUYBYgBhAPAASAFGAcwBYwDwAGEAFQFjAUkBLwBkAH4AcwFJAWMBjgB+AGQANQGIAbYBTwDaAKYAtwG2AYgB2wCmANoAfQF+AQABmgAaAJsAVQEAAX4BcACbABoAaAEXAaQBgwDGADEArQGkARcB0QAxAMYAbQFsAXsBiACWAIcAigF7AWwBqQCHAJYAYwEVAbUBfgDZAC8AVwG1ARUBcgAvANkAuwG8ARoB3wA0AOAAGwEaAbwBNQDgADQAGQETAWsBMwCGAC0AuAFrARMB3AAtAIYArwEGAYsB0wCqACAAcQGLAQYBjAAgAKoAUQErAVIBbABtAEUAKQFSASsBQwBFAG0ATwERAUEBagBbACsAdwFBAREBkgArAFsAXAHCAV0BdwB4AOYAwwFdAcIB5wDmAHgA0wFnAVYB9wBxAIIAvgFWAWcB4gCCAHEAGgEbAU4BNABpADUAJQFOARsBPwA1AGkA+gDKAc4BFADyAO4AzQHOAcoB8QDuAPIAFAFhASwBLgBGAHwAfwEsAWEBnAB8AEYARQEkAUQBYABfAD4ANAFEASQBTgA+AF8AGwEUASUBNQA/AC4ALAElARQBRgAuAD8AvwEIAVkB4wB0ACIAdAFZAQgBjwAiAHQAYAFZAVoBewB1AHQAVAFaAVkBbwB0AHUAAQATABIBAQAsABMAYgESARMAfQATACwA+AAZAcgBAwDsADMAawHIARkBhgAzAOwAqQGqAasBzQDPAM4AtAGrAaoB2ADOAM8AfAF9AfwAmQAWAJoAAAH8AH0BGgCaABYAhwGJAQ0BpQAnAKcACwENAYkBJQCnACcAxwCsAcgAxwDIANAApQHIAKwByQDQAMgASgFJAQoBZQAkAGQAcwEKAUkBjgBkACQApgGwAREBygArANQAHwERAbABOQDUACsAIgH6AEgBPABjABQAzgFIAfoA8gAUAGMAAgEeAYEBHACeADgAgAGBAR4BnQA4AJ4AVgG+AWEBcQB8AOIACQFhAb4BIwDiAHwAAQGCAQMBGwAdAJ8AgwEDAYIBoACfAB0ArgGmAa8B0gDTAMoAqAGvAaYBzADKANMAvQFWARQB4QAuAHEAYQEUAVYBfABxAC4AqAGmAU8BzABqAMoAEQFPAaYBKwDKAGoAMgEkATMBTABNAD4ARQEzASQBYAA+AE0AbgG/AWABiQB7AOMAWQFgAb8BdADjAHsALgEMAS8BSABJACYADwEvAQwBKQAmAEkAcwFmAQoBjgAkAIEApwEKAWYBywCBACQARwEmAcwBYgDwAEAAxwHMASYB6wBAAPAAJgFLARYBQAAwAGYAFwEWAUsBMQBmADAALwEPATABSQBKACkAEAEwAQ8BKgApAEoAqwG0AbIBzwDWANgAsAGyAbQB1ADYANYAMAEQAZgBSgC4ACoAlwGYARABtwAqALgAigGuAYsBqQCqANIArwGLAa4B0wDSAKoAiwFxAXoBqgCVAIwAkAF6AXEBsACMAJUAKAFOASsBQgBFAGkATQErAU4BaABpAEUAoQGoAF8BwQB6AKgABgBfAagABgCoAHoAGAGbAWABMgB7ALsAeAFgAZsBkwC7AHsAPwFAAUUBWQBgAFoAMwFFAUABTQBaAGAAHQEnAVABNwBrAEEAKAFQAScBQgBBAGsAlAFAAZMBtACzAFoAPwGTAUABWQBaALMASgFcAUkBZQBkAHcAXQFJAVwBeAB3AGQATgElAU0BaQBoAD8AKgFNASUBRAA/AGgAQwHGAW4BXQCJAOoAvwFuAcYB4wDqAIkAEAA7AQ8AEAAPAFUAPAEPADsBVgBVAA8ArQEXAWYB0QCBADEASwFmARcBZgAxAIEADwA8AQ4ADwAOAFYAPQEOADwBVwBWAA4ACAAdAQkACAAJADcAUAEJAB0BawA3AAkASQFdARUBZAAvAHgAXgEVAV0BeQB4AC8A/AD9AHwBFgCZABcAdgF8Af0AkQAXAJkAkgGTAT4BsgBYALMAPwE+AZMBWQCzAFgAXwEGAKMBegDEAAYAxQCjAQYAxQAGAMQARAE+AUUBXwBgAFgAPwFFAT4BWQBYAGAAjQFvAW0BrACIAIoAbAFtAW8BhwCKAIgAIAGzAY0BOgCsANcAbwGNAbMBigDXAKwAtgG3AVgB2gBzANsAFgFYAbcBMADbAHMADwE3ARABKQAqAFEANgEQATcBUABRACoABQAZAcMABQDDADMA+ADDABkBAwAzAMMAEQEfAXcBKwCSADkAIwF3AR8BPQA5AJIAjAGsAa8AqwCvANAAxwCvAKwBxwDQAK8ADAE4AQ8BJgApAFIANwEPATgBUQBSACkAvAG9ARsB4AA1AOEAFAEbAb0BLgDhADUA/gBTAXUBGACQAG4AhgF1AVMBowBuAJAAJwEaASgBQQBCADQATgEoARoBaQA0AEIAWgHAAVsBdQB2AOQAwQFbAcAB5QDkAHYAxgFkAb8B6gDjAH8ACAG/AWQBIgB/AOMAUAEoAVEBawBsAEIAKwFRASgBRQBCAGwAlwBRAQoAlwAKAGwAUgEKAFEBbQBsAAoAFgG3ASYBMABAANsAxwEmAbcB6wDbAEAAlwGfASQBtwA+AL8ANAEkAZ8BTgC/AD4AZgFzAa0BgQDRAI4AYwGtAXMBfgCOANEAWQF0AVQBdABvAI8ACQFUAXQBIwCPAG8AhAGGAdIBoQD2AKMA+QDSAYYBBwCjAPYAYAFaARgBewAyAHUAWwEYAVoBdgB1ADIAJwG6ARoBQQA0AN4AuwEaAboB3wDeADQAEwBeAGIBEwB9AF4AcgFiAV4AjQBeAH0AJwEdAboBQQDeADcAuQG6AR0B3QA3AN4AowHFAPgAxAADAMUAwwD4AMUAwwDFAAMAZwEHAf8AggAZACEA+QD/AAcBBwAhABkAEwESAbgBLQDcACwAyQG4ARIB7QAsANwALAF/AS0BRgBHAJwAcAEtAX8BiwCcAEcAoQFfAdEBwQD1AHoAnAHRAV8BvAB6APUA0gEHAdMB9gD3ACEAZwHTAQcBggAhAPcAhQH7AHABogCLABUALQFwAfsARwAVAIsAdgGCAXwBkQCZAJ8AgQF8AYIBngCfAJkAewGKAXoBlgCVAKkAiwF6AYoBqgCpAJUAXwGjAZwBegC8AMQAjwGcAaMBrgDEALwAqgFCAbQBzgDYAFwAmgG0AUIBugBcANgAgwF1AYQBoAChAJAAhgGEAXUBowCQAKEAiQFGAaQApwCkAGEAAgCkAEYBAgBhAKQAYgFyAc0BfQDxAI0AzgHNAXIB8gCNAPEAAAALAaQAAACkACUAiQGkAAsBpwAlAKQACwAMAC4BCwBIAAwADAEuAQwAJgAMAEgAggF2AYMBnwCgAJEAdQGDAXYBkACRAKAADAANAAwBDAAmAA0AOAEMAQ0AUgANACYAJQEsASoBPwBEAEYALQEqASwBRwBGAEQAVAEJAQUBbwAfACMAvgEFAQkB4gAjAB8AfAGBAX0BmQCaAJ4AgAF9AYEBnQCeAJoAGAFKAakBMgDNAGUACgGpAUoBJABlAM0ApwGHAaoBywDOAKUAQgGqAYcBXAClAM4ArQFjAaQB0QDGAH4AtQGkAWMB2QB+AMYAhwFHAYkBpQCnAGIARgGJAUcBYQBiAKcAyQG2AbgB7QDcANoAWAG4AbYBcwDaANwAfgFqAVUBmwBwAIUAzwFVAWoB8wCFAHAAyQHNAcsB7QDvAPEAygHLAc0B7gDxAO8AsgGuAWwB1gCHANIAigFsAa4BqQDSAIcAngHPAY4BvgCtAPMAagGOAc8BhQDzAK0ABgGsAXEBIACMANAAjAFxAawBqwDQAIwAyQESAc0B7QDxACwAYgHNARIBfQAsAPEAPAGTAT0BVgBXALMAkgE9AZMBsgCzAFcAOwGUATwBVQBWALQAkwE8AZQBswC0AFYAOgGVATsBVABVALUAlAE7AZUBtAC1AFUAOQGWAToBUwBUALYAlQE6AZYBtQC2AFQAogGWAaUBwgDJALYAOQGlAZYBUwC2AMkAbgGRAUMBiQBdALEAaQFDAZEBhACxAF0AmAGXATIBuABMALcAJAEyAZcBPgC3AEwAmAEyAZkBuAC5AEwAIwGZATIBPQBMALkAmgGZAR8BugA5ALkAIwEfAZkBPQC5ADkAtAGaAbAB2ADUALoAHwGwAZoBOQC6ANQAsgGgAasB1gDPAMAAmwGrAaABuwDAAM8ACAFwAXQBIgCPAIsAfwF0AXABnACLAI8AyQHLAbYB7QDaAO8ANQG2AcsBTwDvANoAYAF4AW4BewCJAJMAkQFuAXgBsQCTAIkABAABABMBBAAtAAEAEgETAQEALAABAC0ArAEGAaUB0ADJACAAogGlAQYBwgAgAMkARwFmASYBYgBAAIEASwEmAWYBZgCBAEAAbwGzAaABigDAANcAsQGgAbMB1QDXAMAAxwG3ASEB6wA7ANsAiAEhAbcBpgDbADsASAHOAUYBYwBhAPIAcgFGAc4BjQDyAGEARgFyAQIAYQACAI0AXgACAHIBXgCNAAIAzAHHATEB8ABLAOsAIQExAccBOwDrAEsAwAFTAcEB5ADlAG4A/gDBAVMBGABuAOUABQG+Af8AHwAZAOIAZwH/AL4BggDiABkAwQH+AMIB5QDmABgA/QDCAf4AFwAYAOYAwgH9AMMB5gDnABcA/ADDAf0AFgAXAOcAwwH8AMQB5wDoABYAAAHEAfwAGgAWAOgAAAFVAcQBGgDoAHAAxQHEAVUB6QBwAOgAnQHQAZ4BvQC+APQAzwGeAdAB8wD0AL4AuQGdAR4B3QA4AL0AngEeAZ0BvgC9ADgAuQEeAboB3QDeADgAAgG6AR4BHAA4AN4AugECAbsB3gDfABwAAQG7AQIBGwAcAN8AvAG7AQMB4AAdAN8AAQEDAbsBGwDfAB0AAwEEAbwBHQDgAB4AvQG8AQQB4QAeAOAABAHTAb0BHgDhAPcAVgG9AdMBcQD3AOEA+gA1AcoBFADuAE8AywHKATUB7wBPAO4AIgExAYgBPACmAEsAIQGIATEBOwBLAKYAzAExAUgB8ABjAEsAIgFIATEBPABLAGMAeAGxAZEBkwCxANUAswGRAbEB1wDVALEA+gAiATUBFABPADwAiAE1ASIBpgA8AE8AmwGgAXgBuwCTAMAAsQF4AaAB1QDAAJMAVQHPAcUBcADpAPMA0AHFAc8B9ADzAOkAxQHQAWUB6QCAAPQA0QFlAdAB9QD0AIAAnAFXAdEBvAD1AHIAZQHRAVcBgAByAPUAtQFXAY8B2QCuAHIAnAGPAVcBvAByAK4AawG4AWgBhgCDANwAWAFoAbgBcwDcAIMAyAGkAY8B7ACuAMYAtQGPAaQB2QDGAK4AyAFrAaQB7ADGAIYAaAGkAWsBgwCGAMYAaQGRASABhAA6ALEAswEgAZEB1wCxADoAYQEJAX8BfACcACMAdAF/AQkBjwAjAJwA/wD5AFMBGQBuAAcAhgFTAfkAowAHAG4ABQH/AMABHwDkABkAUwHAAf8AbgAZAOQADgA9AQ0ADgANAFcAOAENAD0BUgBXAA0APQGSATgBVwBSALIANwE4AZIBUQCyAFIAkgE+ATcBsgBRAFgANgE3AT4BUABYAFEAPgFEATYBWABQAF8AnwE2AUQBvwBfAFAA";
const LABELS_B64 = "BAQEBAQEAAAAAAEBAQEAAAAAAQEBAQAAAAAAAAAABQUFBQAAAAAEBAQEAAAAAAEBAQEAAAAAAAAAAAAAAAABAQEBAQEBAQAAAAAAAAAAAAAAAAAAAAACAgICAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAgICAAAAAAAAAAAAAAAAAgICAgICAgIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABQUFBQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAFBQUFAAAAAAAAAAAAAAAAAwMDAwAAAAAAAAAAAgICAgMDAwMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAICAgIAAAAAAQEBAQAAAAAAAAAAAAAAAAEBAQEAAAAAAQEBAQAAAAAAAAAAAAAFBQAAAAAAAAAAAgICAgMDAwMCAgICAAAAAAUFBQUAAAAAAgICAgAAAAACAgICAAAAAAAAAAAAAAAAAgICAgAAAAACAgICAAAAAAAAAAAAAAAAAQEBAQAAAAAAAAAAAAAAAAEBAQEAAAAAAAAAAAMDAwMAAAAAAAAAAAAAAAAFBQUFAAAAAAEBAQEAAAAAAAAAAAQEBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQEBAQAAAAAAAAAAAAAAAAEBAQEAAAAAAAAAAAAAAAAAQEBAQQEBAQBAQEBAAAAAAAAAAAEBAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAgICAgICAgICAgIAAAAAAAAAAAAAAAABAQICAQEBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAQEBAQEBAQEBAQEBAQEBA==";

function b64bytes(s) {
  const b = atob(s), u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
  return u;
}
const FACE_TRIS_ALL = new Uint16Array(b64bytes(TRIS_B64).buffer);
const FACE_LABELS_ALL = b64bytes(LABELS_B64);
const FACE_TRIS = [], FACE_LABELS = [];
for (let i = 0; i < FACE_LABELS_ALL.length; i++) {
  if (FACE_LABELS_ALL[i] === 4) continue;
  FACE_TRIS.push(FACE_TRIS_ALL[i * 3], FACE_TRIS_ALL[i * 3 + 1], FACE_TRIS_ALL[i * 3 + 2]);
  FACE_LABELS.push(FACE_LABELS_ALL[i]);
}

// ======================================================================= math helpers
const sub = (a, b) => a.map((v, i) => v - b[i]);
const add = (a, b) => a.map((v, i) => v + b[i]);
const mul = (a, s) => a.map(v => v * s);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = a => Math.hypot(...a);
const unit = a => { const l = len(a); return l > 1e-9 ? mul(a, 1 / l) : a.map(() => 0); };
const lerp = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const mean = pts => mul(pts.reduce((s, p) => add(s, p)), 1 / pts.length);
const dist = (a, b) => len(sub(a, b));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const L2 = unit([-0.55, -0.85]);
const L3 = unit([-0.45, -0.6, -0.66]);

const shade = (c, f = 0.72) => c.map(v => v * f);
const tint = (c, f = 0.35) => c.map(v => v + (255 - v) * f);
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const css = c => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;

function hull(pts) { // monotone chain convex hull of 2D points
  const p = pts.map(q => [q[0], q[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop();
    up.push(q);
  }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

function rng(seed) { // small deterministic random generator
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}

// Unit sphere mesh for the back of the head / hair.
function makeSphere(nlat = 10, nlon = 18) {
  const V = [[0, 1, 0]], T = [];
  for (let i = 1; i < nlat; i++) {
    const th = Math.PI * i / nlat;
    for (let j = 0; j < nlon; j++) {
      const ph = 2 * Math.PI * j / nlon;
      V.push([Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)]);
    }
  }
  V.push([0, -1, 0]);
  for (let j = 0; j < nlon; j++) T.push(0, 1 + j, 1 + (j + 1) % nlon);
  for (let i = 0; i < nlat - 2; i++) for (let j = 0; j < nlon; j++) {
    const a = 1 + i * nlon + j, b = 1 + i * nlon + (j + 1) % nlon, c = a + nlon, d = b + nlon;
    T.push(a, c, b, b, c, d);
  }
  const last = V.length - 1, base = 1 + (nlat - 2) * nlon;
  for (let j = 0; j < nlon; j++) T.push(last, base + (j + 1) % nlon, base + j);
  return { V, T };
}
const SPHERE = makeSphere();
const SKULL_HAIR = [];
for (let i = 0; i < SPHERE.T.length; i += 3) {
  const c = mean([SPHERE.V[SPHERE.T[i]], SPHERE.V[SPHERE.T[i + 1]], SPHERE.V[SPHERE.T[i + 2]]]);
  SKULL_HAIR.push(c[1] > -0.05 || (c[2] < -0.1 && c[1] > -0.6));
}
const _r = rng(3);
const SKULL_BUMPS = SPHERE.V.map(v => 1 + ((v[1] > -0.05 || (v[2] < -0.1 && v[1] > -0.6)) ? _r() * 0.08 : 0));

// ======================================================================= tracking quality
class OneEuro { // smooth when still, quick when moving
  constructor(mc = 1.3, beta = 0.05, dc = 1.0) { Object.assign(this, { mc, beta, dc, x: null }); }
  static alpha(dt, cutoff) { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); }
  filter(x, t) {
    if (!this.x || this.x.length !== x.length) {
      this.x = Float64Array.from(x); this.dx = new Float64Array(x.length); this.t = t; return this.x;
    }
    const dt = t - this.t;
    if (dt <= 0) return this.x;
    const ad = OneEuro.alpha(dt, this.dc);
    for (let i = 0; i < x.length; i += 3) {
      let sp = 0;
      for (let k = 0; k < 3; k++) {
        const d = (x[i + k] - this.x[i + k]) / dt;
        this.dx[i + k] = ad * d + (1 - ad) * this.dx[i + k];
        sp += this.dx[i + k] ** 2;
      }
      const a = OneEuro.alpha(dt, this.mc + this.beta * Math.sqrt(sp));
      for (let k = 0; k < 3; k++) this.x[i + k] = a * x[i + k] + (1 - a) * this.x[i + k];
    }
    this.t = t;
    return this.x;
  }
}
const toPts = f => { const P = []; for (let i = 0; i < f.length; i += 3) P.push([f[i], f[i + 1], f[i + 2]]); return P; };

// ======================================================================= 3D view
const view = { yaw: 0, pitch: 0, zoom: 1, spin: false, dirty: true };
function viewMatrix() {
  const cy = Math.cos(view.yaw * Math.PI / 180), sy = Math.sin(view.yaw * Math.PI / 180);
  const cp = Math.cos(view.pitch * Math.PI / 180), sp = Math.sin(view.pitch * Math.PI / 180);
  // Rx(pitch) * Ry(yaw)
  return [[cy, 0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]];
}

class Projector {
  // World: video pixels (x mirrored for the selfie camera), z = depth away from the camera.
  constructor(R, pivot, vw, vh, k, cx, cy) { Object.assign(this, { R, pivot, vw, vh, k, cx, cy, f: vw * 3 }); }
  view(p) {
    const d = [p[0] - this.pivot[0], p[1] - this.pivot[1], p[2] - this.pivot[2]], R = this.R;
    return [dot(R[0], d), dot(R[1], d), dot(R[2], d)];
  }
  screen(v) {
    const s = this.f / Math.max(this.f + v[2], this.f * 0.2);
    return [this.cx + (this.pivot[0] - this.vw / 2 + v[0] * s) * this.k,
      this.cy + (this.pivot[1] - this.vh / 2 + v[1] * s) * this.k, s * this.k];
  }
  pt(p) { const v = this.view(p); const s = this.screen(v); return { v, xy: [s[0], s[1]], s: s[2] }; }
  pts(P) { return P.map(p => this.pt(p)); }
  mesh(P) { // for meshes: flat view coords + flat screen coords
    const V = new Float64Array(P.length * 3), XY = new Float64Array(P.length * 2);
    P.forEach((p, i) => {
      const v = this.view(p), s = this.screen(v);
      V[i * 3] = v[0]; V[i * 3 + 1] = v[1]; V[i * 3 + 2] = v[2]; XY[i * 2] = s[0]; XY[i * 2 + 1] = s[1];
    });
    return { V, XY };
  }
}

// ======================================================================= drawing helpers
function capsulePath(a, b, r1, r2) {
  const p = new Path2D(), th = Math.atan2(b[1] - a[1], b[0] - a[0]);
  p.arc(b[0], b[1], Math.max(r2, 0.5), th - Math.PI / 2, th + Math.PI / 2);
  p.arc(a[0], a[1], Math.max(r1, 0.5), th + Math.PI / 2, th + 3 * Math.PI / 2);
  p.closePath();
  return p;
}
function polyPath(pts) {
  const p = new Path2D();
  pts.forEach((q, i) => i ? p.lineTo(q[0], q[1]) : p.moveTo(q[0], q[1]));
  p.closePath();
  return p;
}
const limbPart = (a, b, r1, r2, color) => ({ path: capsulePath(a, b, r1, r2), color, hl: [a, b, r1, r2] });

// Cel-shaded 2D shapes; outlines first so joined parts look like one piece.
function renderParts(ctx, parts, line, bw, shift) {
  ctx.lineJoin = "round";
  ctx.strokeStyle = css(line);
  ctx.lineWidth = bw * 2;
  for (const p of parts) ctx.stroke(p.path);
  for (const p of parts) {
    ctx.fillStyle = css(shade(p.color));
    ctx.fill(p.path);
    ctx.save();
    ctx.clip(p.path);
    ctx.translate(shift[0], shift[1]);
    ctx.fillStyle = css(p.color);
    ctx.fill(p.path);
    ctx.restore();
    if (p.hl) {
      const [a, b, r1, r2] = p.hl;
      const d = unit(sub(b, a));
      let n = [-d[1], d[0]];
      if (dot(n, L2) < 0) n = mul(n, -1);
      if (dist(a, b) > r1 + r2) {
        const p0 = add(lerp(a, b, 0.15), mul(n, r1 * 0.45)), p1 = add(lerp(a, b, 0.85), mul(n, r2 * 0.45));
        ctx.strokeStyle = css(mix(p.color, [255, 255, 255], p.color[0] + p.color[1] + p.color[2] > 240 ? 0.3 : 0.12));
        ctx.lineWidth = Math.max(1, (r1 + r2) * 0.09);
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
        ctx.strokeStyle = css(line);
        ctx.lineWidth = bw * 2;
      }
    }
  }
}

function outlineHull(ctx, pts, line, bw) {
  const h = hull(pts);
  if (h.length < 3) return;
  ctx.strokeStyle = css(line);
  ctx.lineWidth = bw * 2;
  ctx.lineJoin = "round";
  ctx.stroke(polyPath(h));
}

const _colorCache = new Map();
const SHADES = 14;
function bandColor(c, band) { // band 0 = lit ... SHADES-1 = darkest
  const key = ((c[0] | 0) * 65536 + (c[1] | 0) * 256 + (c[2] | 0)) * 16 + band;
  let s = _colorCache.get(key);
  if (!s) {
    const g = 1.12 - 0.44 * band / (SHADES - 1);
    const f = g > 1 ? c.map(v => v + (255 - v) * (g - 1)) : mul(c, g);
    s = css(f);
    if (_colorCache.size > 4000) _colorCache.clear();
    _colorCache.set(key, s);
  }
  return s;
}

// Toon-shaded triangle mesh, painter-sorted, with smooth (averaged) normals.
function drawMesh(ctx, M, tris, cols, ref, seams, outline) {
  const { V, XY } = M, nt = tris.length / 3;
  const N = new Float64Array(nt * 3), cz = new Float64Array(nt), vn = new Float64Array(V.length);
  for (let t = 0; t < nt; t++) {
    const a = tris[t * 3] * 3, b = tris[t * 3 + 1] * 3, c = tris[t * 3 + 2] * 3;
    const e1x = V[b] - V[a], e1y = V[b + 1] - V[a + 1], e1z = V[b + 2] - V[a + 2];
    const e2x = V[c] - V[a], e2y = V[c + 1] - V[a + 1], e2z = V[c + 2] - V[a + 2];
    let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const mx = (V[a] + V[b] + V[c]) / 3, my = (V[a + 1] + V[b + 1] + V[c + 1]) / 3, mz = (V[a + 2] + V[b + 2] + V[c + 2]) / 3;
    if (nx * (mx - ref[0]) + ny * (my - ref[1]) + nz * (mz - ref[2]) < 0) { nx = -nx; ny = -ny; nz = -nz; }
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    N[t * 3] = nx; N[t * 3 + 1] = ny; N[t * 3 + 2] = nz; cz[t] = mz;
    for (const v of [a, b, c]) { vn[v] += nx; vn[v + 1] += ny; vn[v + 2] += nz; }
  }
  const lamV = new Float64Array(V.length / 3);
  for (let i = 0; i < lamV.length; i++) {
    const x = vn[i * 3], y = vn[i * 3 + 1], z = vn[i * 3 + 2], l = Math.hypot(x, y, z) || 1;
    lamV[i] = (x * L3[0] + y * L3[1] + z * L3[2]) / l;
  }
  const order = [];
  for (let t = 0; t < nt; t++) if (N[t * 3 + 2] < 0.12) order.push(t);
  order.sort((p, q) => cz[q] - cz[p]);
  ctx.lineJoin = "round";
  if (outline) { // a thick line around exactly the triangles we can see
    const sil = new Path2D();
    for (const t of order) {
      const a = tris[t * 3], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
      sil.moveTo(XY[a * 2], XY[a * 2 + 1]); sil.lineTo(XY[b * 2], XY[b * 2 + 1]); sil.lineTo(XY[c * 2], XY[c * 2 + 1]); sil.closePath();
    }
    ctx.strokeStyle = css(outline.line); ctx.lineWidth = outline.bw * 2; ctx.stroke(sil);
    ctx.fillStyle = css(outline.line); ctx.fill(sil);
  }
  ctx.lineWidth = 0.8;
  for (const t of order) {
    const a = tris[t * 3], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
    const lam = (lamV[a] + lamV[b] + lamV[c]) / 3;
    const band = Math.round((1 - clamp((lam + 0.25) / 1.15, 0, 1)) * (SHADES - 1));
    const col = bandColor(cols[t], band);
    ctx.beginPath();
    ctx.moveTo(XY[a * 2], XY[a * 2 + 1]); ctx.lineTo(XY[b * 2], XY[b * 2 + 1]); ctx.lineTo(XY[c * 2], XY[c * 2 + 1]);
    ctx.closePath();
    ctx.fillStyle = col;
    ctx.fill();
    if (seams) { ctx.strokeStyle = col; ctx.stroke(); } // hides hairline gaps between triangles
  }
}
const xyOf = (M, i) => [M.XY[i * 2], M.XY[i * 2 + 1]];

// ======================================================================= the avatar
class Avatar {
  constructor() { this.filters = new Map(); this.shown = null; this.auto = {}; }
  reset() { this.filters.clear(); this.shown = null; }
  smooth(key, flat, t, mc, beta) {
    let f = this.filters.get(key);
    if (!f) { f = new OneEuro(mc, beta); this.filters.set(key, f); }
    return f.filter(flat, t);
  }

  // -------- tracking results -> smoothed 3D points
  build(pr, fr, hr, vw, vh, mirror, t) {
    const X = x => (mirror ? 1 - x : x) * vw;
    const out = { P: null, shown: null, F: null, hands: new Map() };
    if (pr && pr.landmarks && pr.landmarks.length) {
      const lms = pr.landmarks[0], n = lms.length;
      const flat = new Float64Array(n * 3), vis = new Float64Array(n);
      lms.forEach((l, i) => { flat[i * 3] = X(l.x); flat[i * 3 + 1] = l.y * vh; flat[i * 3 + 2] = l.z * vw; vis[i] = l.visibility ?? 1; });
      const W = pr.worldLandmarks && pr.worldLandmarks[0];
      if (W) { // metric depth from the world landmarks, scaled to pixels
        const m = Math.hypot(W[L_SH].x - W[R_SH].x, W[L_SH].y - W[R_SH].y);
        const px = Math.hypot(flat[L_SH * 3] - flat[R_SH * 3], flat[L_SH * 3 + 1] - flat[R_SH * 3 + 1]);
        const k = m > 0.05 ? px / m : vw;
        W.forEach((l, i) => { flat[i * 3 + 2] = l.z * k; });
      }
      // Visibility with hysteresis: half-hidden parts don't flicker.
      this.shown = this.shown ? this.shown.map((s, i) => s ? vis[i] > 0.3 : vis[i] > 0.6) : Array.from(vis, v => v > 0.5);
      const P = toPts(this.smooth("pose", flat, t, 1.3, 0.05));
      const sw = Math.hypot(P[L_SH][0] - P[R_SH][0], P[L_SH][1] - P[R_SH][1]) + 1;
      const zc = (P[L_SH][2] + P[R_SH][2]) / 2;
      for (const p of P) p[2] = zc + clamp(p[2] - zc, -1.6 * sw, 1.6 * sw);
      out.P = P; out.shown = this.shown.slice();
    } else { this.filters.delete("pose"); this.shown = null; }

    if (fr && fr.faceLandmarks && fr.faceLandmarks.length) {
      const lms = fr.faceLandmarks[0], flat = new Float64Array(lms.length * 3);
      lms.forEach((l, i) => { flat[i * 3] = X(l.x); flat[i * 3 + 1] = l.y * vh; flat[i * 3 + 2] = l.z * vw; });
      if (out.P && out.shown[NOSE]) {
        const off = out.P[NOSE][2] - flat[4 * 3 + 2];
        for (let i = 2; i < flat.length; i += 3) flat[i] += off;
      }
      out.F = toPts(this.smooth("face", flat, t, 1.6, 0.08));
    } else this.filters.delete("face");

    const seen = new Set();
    const hands = (hr && hr.landmarks) || [];
    const hd = (hr && (hr.handedness || hr.handednesses)) || [];
    hands.forEach((lms, i) => {
      let key = hd[i] && hd[i][0] ? hd[i][0].categoryName : String(i);
      if (seen.has(key)) key += i;
      seen.add(key);
      const H = lms.map(l => [X(l.x), l.y * vh, l.z * vw]);
      let zoff = null;
      if (out.P) { // attach the hand's depth to the matching wrist
        let best = null;
        for (const wr of [L_WR, R_WR]) {
          const d = Math.hypot(out.P[wr][0] - H[0][0], out.P[wr][1] - H[0][1]);
          if (!best || d < best[0]) best = [d, wr];
        }
        const sw = Math.hypot(out.P[L_SH][0] - out.P[R_SH][0], out.P[L_SH][1] - out.P[R_SH][1]);
        if (best[0] < Math.max(sw, 40) * 0.8) zoff = out.P[best[1]][2];
      }
      if (zoff === null && out.F) { // a hand over the face in a close-up is in front of it
        const xs = out.F.map(p => p[0]), ys = out.F.map(p => p[1]);
        const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
        const hc = mean(H), over = hc[0] > x0 && hc[0] < x1 && hc[1] > y0 && hc[1] < y1;
        zoff = out.F[4][2] - (over ? (x1 - x0) * 0.4 : -(x1 - x0) * 0.2);
      }
      const flat = new Float64Array(H.length * 3);
      H.forEach((p, j) => { flat[j * 3] = p[0]; flat[j * 3 + 1] = p[1]; flat[j * 3 + 2] = p[2] + (zoff ?? 0); });
      out.hands.set(key, toPts(this.smooth("hand" + key, flat, t, 1.6, 0.1)));
    });
    for (const k of [...this.filters.keys()]) if (k.startsWith("hand") && !seen.has(k.slice(4))) this.filters.delete(k);
    return out;
  }

  // -------- real colors from the camera
  updateColors(pix, pw, ph, pr, fr) {
    const sample = (x, y, r) => {
      const cx = Math.round(x * pw), cy = Math.round(y * ph), rr = Math.max(1, Math.round(r * pw));
      const ch = [[], [], []];
      for (let yy = Math.max(0, cy - rr); yy < Math.min(ph, cy + rr); yy++)
        for (let xx = Math.max(0, cx - rr); xx < Math.min(pw, cx + rr); xx++) {
          const o = (yy * pw + xx) * 4;
          ch[0].push(pix[o]); ch[1].push(pix[o + 1]); ch[2].push(pix[o + 2]);
        }
      if (!ch[0].length) return null;
      return ch.map(a => { a.sort((p, q) => p - q); return a[a.length >> 1]; });
    };
    const upd = (key, c, sat = 1.25, vmin = 35) => {
      if (!c) return;
      c = cartoonize(c, sat, vmin);
      const prev = this.auto[key];
      this.auto[key] = prev ? prev.map((v, i) => v + 0.25 * (c[i] - v)) : c;
    };
    if (fr && fr.faceLandmarks && fr.faceLandmarks.length) {
      const F = fr.faceLandmarks[0];
      const fw = Math.abs(F[454].x - F[234].x);
      let skins = SKIN_SPOTS.map(i => sample(F[i].x, F[i].y, fw * 0.04)).filter(Boolean);
      if (skins.length) {
        skins.sort((a, b) => (a[0] + a[1] + a[2]) - (b[0] + b[1] + b[2]));
        skins = skins.slice(0, Math.max(1, Math.floor(skins.length * 2 / 3)));
        upd("skin", mul(mean(skins), 0.92), 1.1, 50);
      }
      const cx = FACE_OVAL.reduce((s, i) => s + F[i].x, 0) / FACE_OVAL.length;
      const cy = FACE_OVAL.reduce((s, i) => s + F[i].y, 0) / FACE_OVAL.length;
      upd("hair", sample(F[10].x + (F[10].x - cx) * 0.32, F[10].y + (F[10].y - cy) * 0.32, fw * 0.05), 1.25, 30);
    }
    if (pr && pr.landmarks && pr.landmarks.length && this.shown && this.shown[L_SH] && this.shown[R_SH]) {
      const P = pr.landmarks[0];
      const sw = Math.hypot(P[L_SH].x - P[R_SH].x, (P[L_SH].y - P[R_SH].y) * ph / pw);
      const mid = [(P[L_SH].x + P[R_SH].x) / 2, (P[L_SH].y + P[R_SH].y) / 2];
      let down = [0, 1];
      if (this.shown[L_HIP] && this.shown[R_HIP]) {
        const hip = [(P[L_HIP].x + P[R_HIP].x) / 2, (P[L_HIP].y + P[R_HIP].y) / 2];
        down = unit(sub(hip, mid));
        upd("pants", sample(hip[0] + down[0] * sw * 0.25, hip[1] + down[1] * sw * 0.25, sw * 0.08));
      }
      upd("shirt", sample(mid[0] + down[0] * sw * 0.4 + (P[L_SH].x - mid[0]) * 0.4,
        mid[1] + down[1] * sw * 0.4 + (P[L_SH].y - mid[1]) * 0.4, sw * 0.08));
    }
  }
  colors(th) {
    const col = { ...th };
    if (th.auto) {
      Object.assign(col, this.auto);
      col.lips = shade(mix(col.skin, [200, 80, 90], 0.45), 0.88);
    }
    return col;
  }

  // -------- one frame
  render(ctx, W, H, B, th, vw, vh, k, opts) {
    const col = this.colors(th);
    const bw = opts.bw;
    let P = B.P, shown = B.shown, body = null;
    if (P && shown[L_SH] && shown[R_SH]) body = { ls: P[L_SH], rs: P[R_SH], P, shown };
    else if (B.F) { // close-up: invent shoulders under the face
      const F = B.F, fw = dist(F[454], F[234]);
      const xh = unit(sub(F[263], F[33])), dn = unit(sub(F[152], F[10]));
      const base = add(add(F[152], mul(dn, fw * 0.55)), [0, 0, fw * 0.5]);
      P = Array.from({ length: 33 }, () => [0, 0, 0]);
      shown = new Array(33).fill(false);
      P[L_SH] = add(base, mul(xh, fw * 1.1)); P[R_SH] = sub(base, mul(xh, fw * 1.1));
      shown[L_SH] = shown[R_SH] = true;
      body = { ls: P[L_SH], rs: P[R_SH], P, shown };
    }
    let pivot;
    if (body) pivot = lerp(body.ls, body.rs, 0.5);
    else if (B.F) pivot = mean(FACE_OVAL.map(i => B.F[i]));
    else if (B.hands.size) pivot = [...B.hands.values()][0][0];
    else pivot = [vw / 2, vh / 2, 0];
    const pj = new Projector(viewMatrix(), pivot, vw, vh, k, W / 2, H / 2);

    const items = [];
    let ground = null;
    if (body) ground = this.bodyItems(items, pj, body, col, bw, opts);
    if (B.F) this.headItems(items, pj, B.F, body, col, bw, opts);
    else if (body && shown[NOSE]) this.simpleHeadItems(items, pj, P, col, bw, opts);
    for (const Hd of B.hands.values()) this.handItems(items, pj, Hd, col, bw);

    drawFloor(ctx, pj, body, vw, vh, th);
    if (ground) drawGround(ctx, pj, ground);
    items.sort((a, b) => b[0] - a[0]);
    for (const [, fn] of items) fn(ctx);
    return items.length > 0;
  }

  // -------- body
  bodyItems(items, pj, body, col, bw, opts) {
    const { ls, rs, P, shown } = body;
    const { line, skin, shirt, pants } = col;
    const sw = Math.max(20, dist(ls.slice(0, 2), rs.slice(0, 2)), dist(ls, rs) * 0.8);
    const xb = unit(sub(ls, rs));
    const hipsReal = !!(shown[L_HIP] && shown[R_HIP]);
    let lh, rh;
    if (hipsReal) { lh = P[L_HIP]; rh = P[R_HIP]; }
    else { // sitting at a desk: guess the hips
      let dn = [-xb[1], xb[0], 0];
      if (dn[1] < 0) dn = mul(dn, -1);
      lh = sub(add(ls, mul(dn, sw * 1.5)), mul(xb, sw * 0.12));
      rh = add(add(rs, mul(dn, sw * 1.5)), mul(xb, sw * 0.12));
    }
    const midSh = lerp(ls, rs, 0.5), midHip = lerp(lh, rh, 0.5);
    const ub = unit(sub(midHip, midSh));
    let zb = unit(cross(xb, ub));
    if (zb[2] > 0) zb = mul(zb, -1);
    const L = dist(midHip, midSh), ar = sw * 0.11;

    // Torso: a 3D shirt/pants shape lofted through rings.
    const rings = [[-0.13, 0.2, 0.13, shirt], [-0.07, 0.4, 0.19, shirt], [0.02, 0.53, 0.23, shirt], [0.12, 0.56, 0.25, shirt], [0.42, 0.50, 0.27, shirt],
      [0.72, 0.43, 0.25, shirt], [0.79, 0.44, 0.25, shade(pants, 0.6)], [1.0, 0.47, 0.26, pants]];
    const N = 14, verts = [], tris = [], cols = [];
    for (const [t, wd, dp] of rings) {
      const c = add(midSh, mul(ub, L * t));
      for (let j = 0; j < N; j++) {
        const a = 2 * Math.PI * j / N;
        verts.push(add(add(c, mul(xb, Math.cos(a) * wd * sw)), mul(zb, Math.sin(a) * dp * sw)));
      }
    }
    const top = verts.length; verts.push(add(midSh, mul(ub, L * rings[0][0])));
    const bot = verts.length; verts.push(add(midSh, mul(ub, L * rings[rings.length - 1][0])));
    for (let r = 0; r < rings.length - 1; r++) for (let j = 0; j < N; j++) {
      const a = r * N + j, b = r * N + (j + 1) % N;
      tris.push(a, a + N, b, b, a + N, b + N);
      cols.push(rings[r + 1][3], rings[r + 1][3]);
    }
    const base = (rings.length - 1) * N;
    for (let j = 0; j < N; j++) {
      tris.push(top, j, (j + 1) % N); cols.push(shirt);
      tris.push(bot, base + (j + 1) % N, base + j); cols.push(pants);
    }
    const center = lerp(midSh, midHip, 0.5);
    items.push([pj.view(center)[2], ctx => {
      drawMesh(ctx, pj.mesh(verts), tris, cols, pj.view(center), opts.seams, { line, bw });
    }]);

    // Legs.
    const feet = [];
    for (const [hip, kn, an, ft] of [[lh, L_KN, L_AN, L_FT], [rh, R_KN, R_AN, R_FT]]) {
      if (!(hipsReal && shown[kn])) continue;
      const pts = [hip, P[kn]].concat(shown[an] ? [P[an]] : []);
      let toe = null;
      if (shown[an]) {
        toe = shown[ft] ? P[ft] : add(P[an], [0, sw * 0.2, -sw * 0.1]);
        toe = add(toe, mul(sub(toe, P[an]), 0.25));
        feet.push(P[an], toe);
      }
      items.push([pj.view(mean(pts))[2], ctx => {
        const q = pj.pts(pts);
        const parts = [limbPart(q[0].xy, q[1].xy, sw * 0.17 * q[0].s, sw * 0.14 * q[1].s, pants)];
        if (q.length > 2) parts.push(limbPart(q[1].xy, q[2].xy, sw * 0.14 * q[1].s, sw * 0.105 * q[2].s, pants));
        renderParts(ctx, parts, line, bw, mul(L2, sw * 0.05 * q[0].s));
        if (toe) {
          const a = pj.pt(pts[2]), b = pj.pt(toe);
          renderParts(ctx, [{ path: capsulePath(a.xy, b.xy, sw * 0.11 * a.s, sw * 0.085 * b.s), color: col.shoes }],
            line, bw, mul(L2, sw * 0.03 * a.s));
        }
      }]);
    }

    // Arms: upper arm + forearm + sleeve.
    for (const [sh, el, wr] of [[ls, L_EL, L_WR], [rs, R_EL, R_WR]]) {
      if (!shown[el]) continue;
      const sh2 = add(sh, mul(ub, ar * 0.55)); // the arm hangs from just under the top of the shoulder
      const pts = [sh2, P[el]].concat(shown[wr] ? [P[wr]] : []);
      items.push([pj.view(mean(pts))[2] - sw * 0.15, ctx => {
        const q = pj.pts(pts);
        const parts = [limbPart(q[0].xy, q[1].xy, ar * q[0].s, ar * 0.85 * q[1].s, skin)];
        if (q.length > 2) parts.push(limbPart(q[1].xy, q[2].xy, ar * 0.85 * q[1].s, ar * 0.68 * q[2].s, skin));
        renderParts(ctx, parts, line, bw, mul(L2, ar * 0.35 * q[0].s));
        const sl = lerp(q[0].xy, q[1].xy, 0.55);
        renderParts(ctx, [limbPart(q[0].xy, sl, ar * 1.08 * q[0].s, ar * 1.0 * q[1].s, shirt)],
          line, bw, mul(L2, ar * 0.35 * q[0].s));
      }]);
    }
    if (feet.length >= 4) {
      const xs = feet.map(p => p[0]);
      return { c: mean(feet), rx: (Math.max(...xs) - Math.min(...xs)) / 2 + sw * 0.45, rz: sw * 0.35 };
    }
    return null;
  }

  // -------- head
  headItems(items, pj, F, body, col, bw, opts) {
    const { line, skin, hair } = col;
    const c = mean(FACE_OVAL.map(i => F[i]));
    const fw = dist(F[454], F[234]), fh = dist(F[152], F[10]);
    const xh = unit(sub(F[263], F[33]));
    let yh = sub(F[10], F[152]);
    yh = unit(sub(yh, mul(xh, dot(yh, xh))));
    let zh = unit(cross(xh, yh));
    if (zh[2] > 0) zh = mul(zh, -1);
    const skullC = add(add(c, mul(zh, -fw * 0.40)), mul(yh, fh * 0.18));
    const rad = [fw * 0.57, fh * 0.64, fw * 0.66];
    const skullV = SPHERE.V.map((v, i) => {
      const b = SKULL_BUMPS[i];
      return add(add(add(skullC, mul(xh, v[0] * b * rad[0])), mul(yh, v[1] * b * rad[1])), mul(zh, v[2] * b * rad[2]));
    });
    const skullCols = SKULL_HAIR.map(h => h ? hair : skin);
    const labCol = { 0: skin, 1: shade(col.lips, 0.8), 2: col.lips, 3: shade(hair, 0.8), 5: hair };
    const faceCols = FACE_LABELS.map(l => labCol[l]);
    const neckTop = add(sub(c, mul(yh, fh * 0.25)), mul(zh, -fw * 0.35));
    const neckBot = body ? add(lerp(body.ls, body.rs, 0.5), mul(yh, dist(body.ls, body.rs) * 0.06)) : sub(neckTop, mul(yh, fh * 0.6));
    const sw = body ? dist(body.ls, body.rs) : fw * 2.2;

    items.push([pj.view(c)[2] + fw * 0.15, ctx => {
      const n0 = pj.pt(neckBot), n1 = pj.pt(neckTop);
      const nr = Math.max(sw * 0.14, fw * 0.38);
      renderParts(ctx, [limbPart(n0.xy, n1.xy, nr * n0.s, nr * 0.92 * n1.s, skin)], line, bw, mul(L2, sw * 0.04 * n0.s));
      const MS = pj.mesh(skullV), MF = pj.mesh(F);
      const ref = pj.view(skullC);
      const sil = [];
      for (let i = 0; i < skullV.length; i++) sil.push(xyOf(MS, i));
      for (const i of FACE_OVAL) sil.push(xyOf(MF, i));
      outlineHull(ctx, sil, line, bw);
      drawMesh(ctx, MS, SPHERE.T, skullCols, ref, opts.seams);
      const R = pj.R, fwd = [dot(R[0], zh), dot(R[1], zh), dot(R[2], zh)];
      const facing = fwd[2] < -0.12;
      const P2 = i => xyOf(MF, i);

      // Ears: little 3D discs on the sides of the head.
      for (const side of [234, 454]) {
        const o = unit(sub(F[side], c));
        if (dot(R[2], o) > 0.35) continue;
        const a = unit(add(mul(zh, -0.6), mul(o, 0.8)));
        const ec = add(add(F[side], mul(a, fw * 0.05)), mul(zh, -fw * 0.06));
        const ring = [];
        for (let j = 0; j < 16; j++) {
          const tt = 2 * Math.PI * j / 16;
          ring.push(pj.pt(add(add(ec, mul(yh, Math.sin(tt) * fh * 0.13)), mul(a, Math.cos(tt) * fw * 0.09))).xy);
        }
        renderParts(ctx, [{ path: polyPath(ring), color: skin }], line, bw * 0.8, mul(L2, fw * 0.01 * pj.k));
        const m = mean(ring);
        ctx.fillStyle = css(shade(skin, 0.75));
        ctx.fill(polyPath(ring.map(p => lerp(m, p, 0.5))));
      }

      if (facing) {
        // Eyeballs sit behind the eye holes of the mesh.
        for (const e of EYES) {
          const poly = e.map(P2), ec = mean(poly), big = poly.map(p => lerp(ec, p, 1.15));
          const path = polyPath(big);
          ctx.fillStyle = "rgb(242,242,245)";
          ctx.fill(path);
          const ii = IRISES.reduce((b, k) => dist(P2(k), ec) < dist(P2(b), ec) ? k : b);
          const ic = P2(ii), ir = dist(P2(ii + 1), ic) * 1.05;
          ctx.save(); ctx.clip(path);
          const circ = (p, r, c2) => { ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(0.5, r), 0, 7); ctx.fillStyle = c2; ctx.fill(); };
          circ(ic, ir, css(shade(col.eye, 0.7)));
          circ([ic[0], ic[1] + ir * 0.12], ir * 0.8, css(col.eye));
          circ(ic, ir * 0.45, "rgb(15,15,20)");
          circ(add(ic, mul(L2, ir * 0.45)), ir * 0.25, "#fff");
          ctx.restore();
        }
        // Inside of the mouth: dark, with teeth and tongue.
        const inner = LIPS_INNER.map(P2);
        const mw = dist(P2(61), P2(291)), gap = dist(P2(13), P2(14));
        const mpath = polyPath(inner);
        ctx.fillStyle = "rgb(90,30,50)";
        ctx.fill(mpath);
        if (gap > mw * 0.06) {
          const dn2 = unit(sub(P2(152), P2(10)));
          ctx.save(); ctx.clip(mpath);
          const topLip = inner.slice(0, 11);
          const teeth = topLip.concat(topLip.map(p => add(p, mul(dn2, Math.max(gap * 0.38, mw * 0.06)))).reverse());
          ctx.fillStyle = "rgb(245,242,240)";
          ctx.fill(polyPath(teeth));
          const tc = sub(P2(14), mul(dn2, gap * 0.15));
          ctx.beginPath(); ctx.ellipse(tc[0], tc[1], Math.max(1, mw * 0.28), Math.max(1, gap * 0.4), 0, 0, 7);
          ctx.fillStyle = "rgb(225,110,120)"; ctx.fill();
          ctx.restore();
        }
      }

      // The face: your real face shape as a toon-shaded 3D mesh.
      drawMesh(ctx, MF, FACE_TRIS, faceCols, ref, opts.seams);

      if (facing) {
        ctx.strokeStyle = css(line);
        ctx.lineCap = "round";
        const upv = unit(sub(P2(10), P2(152)));
        for (const e of EYES) {
          const ec = mean(e.map(P2)), up9 = e.slice(0, 9).map(i => lerp(ec, P2(i), 1.1));
          const ew = dist(up9[0], up9[8]);
          ctx.lineWidth = Math.max(1.5, ew * 0.1);
          ctx.beginPath(); up9.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
          ctx.lineWidth = Math.max(1, ew * 0.06);
          for (let j = 0; j < 3; j++) {
            const p = up9[j], d = unit(add(mul(unit(sub(p, ec)), 0.6), mul(upv, 0.8)));
            const q = add(p, mul(d, ew * (0.28 - 0.06 * j)));
            ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
          }
        }
        for (const i of CHEEKS) { // blush
          const p = P2(i), r = fw * 0.09 * pj.k;
          const g = ctx.createRadialGradient(p[0], p[1], 0, p[0], p[1], r);
          g.addColorStop(0, "rgba(245,120,130,0.35)"); g.addColorStop(1, "rgba(245,120,130,0)");
          ctx.fillStyle = g; ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 7); ctx.fill();
        }
        ctx.strokeStyle = css(shade(col.lips, 0.45));
        ctx.lineWidth = Math.max(1, bw * 0.7);
        ctx.beginPath(); LIPS_INNER.slice(0, 11).map(P2).forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
        ctx.stroke();
      }
    }]);
  }

  simpleHeadItems(items, pj, P, col, bw, opts) { // head from the body tracker only
    const sw = dist(P[L_SH], P[R_SH]), r = Math.max(20, sw * 0.36);
    const xh = dist(P[L_EYE], P[R_EYE]) > 1 ? unit(sub(P[L_EYE], P[R_EYE])) : [1, 0, 0];
    let yh = [0, -1, 0];
    yh = unit(sub(yh, mul(xh, dot(yh, xh))));
    let zh = unit(cross(xh, yh));
    if (zh[2] > 0) zh = mul(zh, -1);
    const c = sub(P[NOSE], mul(zh, r * 0.6));
    const V = SPHERE.V.map((v, i) => {
      const b = SKULL_BUMPS[i];
      return add(add(add(c, mul(xh, v[0] * b * r)), mul(yh, v[1] * b * r * 1.1)), mul(zh, v[2] * b * r));
    });
    const cols = [];
    for (let i = 0; i < SPHERE.T.length; i += 3) {
      const cy = (SPHERE.V[SPHERE.T[i]][1] + SPHERE.V[SPHERE.T[i + 1]][1] + SPHERE.V[SPHERE.T[i + 2]][1]) / 3;
      cols.push(SKULL_HAIR[i / 3] && cy > 0.3 ? col.hair : col.skin);
    }
    const mid = lerp(P[L_SH], P[R_SH], 0.5);
    items.push([pj.view(c)[2], ctx => {
      const a = pj.pt(mid), b = pj.pt(c);
      renderParts(ctx, [limbPart(a.xy, b.xy, sw * 0.13 * a.s, sw * 0.12 * b.s, col.skin)], col.line, bw, mul(L2, sw * 0.04 * a.s));
      const M = pj.mesh(V), xy = [];
      for (let i = 0; i < V.length; i++) xy.push(xyOf(M, i));
      outlineHull(ctx, xy, col.line, bw);
      drawMesh(ctx, M, SPHERE.T, cols, pj.view(c), opts.seams);
      if (dot(pj.R[2], zh) < -0.2) for (const e of [L_EYE, R_EYE]) {
        const q = pj.pt(P[e]);
        ctx.beginPath(); ctx.arc(q.xy[0], q.xy[1], Math.max(2, r * 0.1 * q.s), 0, 7);
        ctx.fillStyle = css(col.line); ctx.fill();
      }
    }]);
  }

  // -------- hands
  handItems(items, pj, H, col, bw) {
    const { skin, line } = col;
    const s3 = dist(H[9], H[0]), fr = Math.max(2, s3 * 0.11);
    const side = mul(unit(sub(H[17], H[5])), s3 * 0.28);
    const palm = [0, 1, 2, 5, 9, 13, 17].map(i => H[i]).concat([add(H[0], side), sub(H[0], mul(side, 0.6))]);
    items.push([pj.view(mean(palm))[2], ctx => {
      const q = pj.pts(palm), h = hull(q.map(p => p.xy));
      renderParts(ctx, [{ path: polyPath(h), color: skin }], line, bw, mul(L2, fr * 0.35 * q[0].s));
    }]);
    for (const chain of FINGERS) {
      const pts = chain.map(i => H[i]);
      items.push([pj.view(mean(pts))[2] - fr * 0.3, ctx => {
        const q = pj.pts(pts), r = fr * (chain[0] === 1 ? 1.15 : 1);
        const parts = [];
        for (let j = 0; j < q.length - 1; j++)
          parts.push(limbPart(q[j].xy, q[j + 1].xy, r * (1 - 0.08 * j) * q[j].s, r * (0.92 - 0.08 * j) * q[j + 1].s, skin));
        renderParts(ctx, parts, line, bw, mul(L2, fr * 0.35 * q[0].s));
        const tip = q[q.length - 1], d = unit(sub(tip.xy, q[q.length - 2].xy));
        const nc = sub(tip.xy, mul(d, fr * 0.15 * tip.s));
        ctx.beginPath();
        ctx.ellipse(nc[0], nc[1], Math.max(1, fr * 0.45 * tip.s), Math.max(1, fr * 0.4 * tip.s), Math.atan2(d[1], d[0]), 0, 7);
        ctx.fillStyle = css(tint(skin, 0.45)); ctx.fill();
      }]);
    }
  }
}

function cartoonize([r, g, b], sat, vmin) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let h = 0;
  if (d) h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  h *= 60; if (h < 0) h += 360;
  let s = mx ? d / mx : 0, v = mx;
  s = Math.min(1, s * sat); v = clamp(v, vmin, 245);
  const C = v * s, X = C * (1 - Math.abs((h / 60) % 2 - 1)), m = v - C;
  const [r1, g1, b1] = h < 60 ? [C, X, 0] : h < 120 ? [X, C, 0] : h < 180 ? [0, C, X] : h < 240 ? [0, X, C] : h < 300 ? [X, 0, C] : [C, 0, X];
  return [r1 + m, g1 + m, b1 + m];
}

// ======================================================================= floor & background
function drawFloor(ctx, pj, body, vw, vh, th) {
  let floorY = vh * 0.97;
  if (body) {
    const f = [L_AN, R_AN, L_FT, R_FT].filter(i => body.shown[i]).map(i => body.P[i][1]);
    if (f.length) floorY = Math.max(...f) + 8;
  }
  const step = vw / 8, cx = pj.pivot[0], cz = pj.pivot[2];
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.lineWidth = Math.max(1, pj.k * 0.6);
  const line3 = (a, b) => {
    ctx.beginPath();
    for (let i = 0; i <= 10; i++) {
      const v = pj.view(lerp(a, b, i / 10));
      if (v[2] < -pj.f * 0.7) return;
      const s = pj.screen(v);
      i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]);
    }
    ctx.stroke();
  };
  for (let i = -14; i <= 14; i++) line3([cx + i * step, floorY, cz - 6 * step], [cx + i * step, floorY, cz + 19 * step]);
  for (let j = -6; j <= 19; j++) line3([cx - 14 * step, floorY, cz + j * step], [cx + 14 * step, floorY, cz + j * step]);
}

function drawGround(ctx, pj, g) {
  const pts = [];
  for (let j = 0; j < 16; j++) {
    const t = 2 * Math.PI * j / 16;
    pts.push(pj.pt(add(g.c, [Math.cos(t) * g.rx, 6, Math.sin(t) * g.rz])).xy);
  }
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const rx = (Math.max(...xs) - Math.min(...xs)) / 2, ry = Math.max(2, (Math.max(...ys) - Math.min(...ys)) / 2);
  ctx.save();
  ctx.translate(cx, cy); ctx.scale(rx, ry);
  const gr = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
  gr.addColorStop(0, "rgba(0,0,0,0.4)"); gr.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(0, 0, 1, 0, 7); ctx.fill();
  ctx.restore();
}

const bgCache = { key: null, canvas: null };
function background(W, H, th) {
  const key = `${W}x${H}:${th.name}`;
  if (bgCache.key === key) return bgCache.canvas;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d");
  const lin = g.createLinearGradient(0, 0, 0, H);
  lin.addColorStop(0, css(th.bg1)); lin.addColorStop(1, css(th.bg2));
  g.fillStyle = lin; g.fillRect(0, 0, W, H);
  const r = rng(7), S = Math.max(W, H);
  for (let i = 0; i < 22; i++) {
    const x = r() * W, y = r() * H * 0.8, rad = (0.02 + r() * 0.05) * S, a = 0.05 + r() * 0.1;
    const rg = g.createRadialGradient(x, y, 0, x, y, rad);
    rg.addColorStop(0, `rgba(255,255,255,${a})`); rg.addColorStop(0.7, `rgba(255,255,255,${a * 0.7})`);
    rg.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = rg; g.beginPath(); g.arc(x, y, rad, 0, 7); g.fill();
  }
  const vg = g.createRadialGradient(W / 2, H / 2, S * 0.2, W / 2, H / 2, S * 0.75);
  vg.addColorStop(0, "rgba(0,0,0,0)"); vg.addColorStop(1, "rgba(0,0,0,0.45)");
  g.fillStyle = vg; g.fillRect(0, 0, W, H);
  bgCache.key = key; bgCache.canvas = c;
  return c;
}

// ======================================================================= app
const $ = id => document.getElementById(id);
const canvas = $("stage"), ctx = canvas.getContext("2d");
const video = $("cam");
const sampler = document.createElement("canvas");
const sctx = sampler.getContext("2d", { willReadFrequently: true });

const state = {
  facing: "user", themeIdx: 0, showCam: true, showDots: false, autoQ: true,
  level: IS_MOBILE ? 1 : 0, frame: 0, fps: 0, lastT: 0, slowSince: null, started: 0,
  pr: null, fr: null, hr: null, B: null, stream: null,
};
const avatar = new Avatar();
let vision = null, Tasks = null, poseModels = {}, faceLm = null, handLm = null, poseLoading = null;

function status(msg) { $("status").textContent = msg; }
function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast.tm); toast.tm = setTimeout(() => t.classList.remove("show"), 1800);
}

// Add ?cpu to the address to skip the GPU (for phones whose graphics driver misbehaves).
const FORCE_CPU = new URLSearchParams(location.search).has("cpu");
const DEBUG = new URLSearchParams(location.search).has("debug"); // ?debug shows timings
async function createTask(Cls, opts) { // try the GPU first, fall back to the CPU
  for (const delegate of FORCE_CPU ? ["CPU"] : ["GPU", "CPU"]) {
    try {
      return await Cls.createFromOptions(vision, { ...opts, baseOptions: { ...opts.baseOptions, delegate } });
    } catch (e) { if (delegate === "CPU") throw e; }
  }
}
// Downloads with a progress readout (the browser caches them for next time).
const dl = { got: {}, total: {} };
function showProgress() {
  const got = Object.values(dl.got).reduce((a, b) => a + b, 0), tot = Object.values(dl.total).reduce((a, b) => a + b, 0);
  if (tot) status(`Downloading the tracking models… ${Math.min(100, Math.round(100 * got / tot))}% (${(got / 1e6).toFixed(1)} of ${(tot / 1e6).toFixed(1)} MB, only the first time)`);
}
async function fetchModel(name) {
  const res = await fetch(MODELS[name]);
  if (!res.ok) throw new Error(`Couldn't download the ${name} model (error ${res.status}). Check your internet and try again.`);
  const size = +res.headers.get("content-length") || 0;
  if (!res.body || !size) return new Uint8Array(await res.arrayBuffer());
  dl.total[name] = size; dl.got[name] = 0;
  const reader = res.body.getReader(), out = new Uint8Array(size);
  let off = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (off + value.length > out.length) return new Uint8Array(await new Response(new Blob([out.slice(0, off), value])).arrayBuffer()); // size lied
    out.set(value, off); off += value.length; dl.got[name] = off; showProgress();
  }
  return out.subarray(0, off);
}
async function getPose(name) {
  if (poseModels[name]) return poseModels[name];
  poseModels[name] = await createTask(Tasks.PoseLandmarker, {
    baseOptions: { modelAssetBuffer: await fetchModel(name) }, runningMode: "VIDEO", numPoses: 1,
  });
  return poseModels[name];
}

async function startCamera() {
  if (state.stream) state.stream.getTracks().forEach(t => t.stop());
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: state.facing, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
  });
  state.stream = stream;
  video.srcObject = stream;
  await video.play();
  avatar.reset();
}

async function start() {
  $("startBtn").disabled = true;
  try {
    status("Starting camera…");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      throw new Error("This browser can't use the camera here. Open the page over https:// in Safari or Chrome.");
    await startCamera();
    status("Loading the tracking models…");
    const files = Promise.all([fetchModel("face"), fetchModel("hand")]);
    files.catch(() => {});
    Tasks = await import(`${MP_CDN}/vision_bundle.mjs`);
    vision = await Tasks.FilesetResolver.forVisionTasks(`${MP_CDN}/wasm`);
    const pose = getPose(LEVELS[state.level].pose);
    const [face, hand] = await files;
    [faceLm, handLm] = await Promise.all([
      createTask(Tasks.FaceLandmarker, { baseOptions: { modelAssetBuffer: face }, runningMode: "VIDEO", numFaces: 1 }),
      createTask(Tasks.HandLandmarker, { baseOptions: { modelAssetBuffer: hand }, runningMode: "VIDEO", numHands: 2 }),
      pose,
    ]);
    status("Starting…");
    keepAwake();
    $("start").classList.add("hidden");
    $("ui").classList.remove("hidden");
    state.started = performance.now();
    toast("Drag to spin • pinch to zoom • double-tap to reset");
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    $("startBtn").disabled = false;
    status("⚠️ " + (e && e.name === "NotAllowedError" ? "Camera permission was denied. Allow it in your browser settings and try again." : (e.message || e)));
  }
}

async function keepAwake() { // stop the phone dimming while you use it
  try { if ("wakeLock" in navigator && !document.hidden) state.wake = await navigator.wakeLock.request("screen"); } catch (e) { /* not allowed */ }
}
document.addEventListener("visibilitychange", async () => {
  if (document.hidden || !state.started) return;
  keepAwake();
  const tr = state.stream && state.stream.getVideoTracks()[0];
  try {
    if (!tr || tr.readyState === "ended") await startCamera(); // iPhone stops the camera in the background
    else if (video.paused) await video.play();
  } catch (e) { toast("Tap the screen to restart the camera"); }
});
canvas.addEventListener("click", () => { if (state.started && video.paused) video.play().catch(() => {}); });

function wantsHands() {
  const lv = LEVELS[state.level];
  if (state.hr && state.hr.landmarks && state.hr.landmarks.length) return true;
  if (state.frame % (5 * lv.handEvery) === 0) return true;
  const pr = state.pr;
  if (pr && pr.landmarks && pr.landmarks.length) {
    for (const i of [L_WR, R_WR, 17, 18, 19, 20]) {
      const l = pr.landmarks[0][i];
      if ((l.visibility ?? 0) > 0.4 && l.x > -0.05 && l.x < 1.05 && l.y > -0.05 && l.y < 1.05) return true;
    }
  }
  return false;
}

let lastVideoTime = -1;
function loop() {
  requestAnimationFrame(loop);
  if (document.hidden || video.readyState < 2) return;
  const now = performance.now();
  const newFrame = video.currentTime !== lastVideoTime;
  if (newFrame) {
    lastVideoTime = video.currentTime;
    const lv = LEVELS[state.level];
    state.frame++;
    const pose = poseModels[lv.pose];
    if (!pose && !poseLoading) poseLoading = getPose(lv.pose).finally(() => { poseLoading = null; });
    const td = performance.now();
    try {
      if (pose) state.pr = pose.detectForVideo(video, now);
      if (state.frame % lv.faceEvery === 0 || !state.fr) state.fr = faceLm.detectForVideo(video, now);
      // Finger tracking may skip frames to save power: keep the last hands meanwhile.
      if (state.frame % lv.handEvery === 0 || !state.hr)
        state.hr = wantsHands() ? handLm.detectForVideo(video, now) : { landmarks: [], handedness: [] };
    } catch (e) { console.warn(e); }
    state.detMs = 0.9 * (state.detMs || 0) + 0.1 * (performance.now() - td);
    const vw = video.videoWidth, vh = video.videoHeight;
    state.B = avatar.build(state.pr, state.fr, state.hr, vw, vh, state.facing === "user", now / 1000);
    if (state.themeIdx === 0 && state.frame % 6 === 0) {
      sampler.width = 120; sampler.height = Math.round(120 * vh / vw);
      sctx.drawImage(video, 0, 0, sampler.width, sampler.height);
      avatar.updateColors(sctx.getImageData(0, 0, sampler.width, sampler.height).data, sampler.width, sampler.height, state.pr, state.fr);
    }
    // frame rate + auto quality
    if (state.lastT) state.fps = 0.9 * state.fps + 0.1 * (1000 / Math.max(1, now - state.lastT));
    state.lastT = now;
    if (state.autoQ && now - state.started > 4000 && state.level < LEVELS.length - 1) {
      if (state.fps < TARGET_FPS) {
        state.slowSince = state.slowSince || now;
        if (now - state.slowSince > 2500) { setLevel(state.level + 1, true); state.slowSince = null; }
      } else state.slowSince = null;
    }
  }
  if (view.spin) { view.yaw = (view.yaw + 1.2) % 360; view.dirty = true; }
  if (newFrame || view.dirty) {
    const tr = performance.now();
    draw();
    state.drawMs = 0.9 * (state.drawMs || 0) + 0.1 * (performance.now() - tr);
    view.dirty = false;
  }
}

function resize() {
  const lv = LEVELS[state.level];
  const dpr = Math.min(window.devicePixelRatio || 1, lv.dpr);
  const w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; view.dirty = true; }
  return dpr;
}

function draw() {
  const dpr = resize();
  const W = canvas.width, H = canvas.height;
  const th = THEMES[state.themeIdx];
  ctx.drawImage(background(W, H, th), 0, 0);
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !state.B) return;
  // Leave room for the button bar at the top.
  const top = ($("bar").getBoundingClientRect().bottom + 6) * dpr;
  const k = Math.min(W / vw, (H - top) / vh) * view.zoom;
  const drew = avatar.render(ctx, W, H + top, state.B, th, vw, vh, k,
    { bw: Math.max(1.2, 1.6 * dpr), seams: LEVELS[state.level].seams });
  if (!drew) {
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.font = `${Math.round(22 * dpr)}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.fillText("Step into view!", W / 2, H / 2);
  }
  if (state.showCam) drawPreview(dpr);
  $("info").textContent = `${state.fps.toFixed(0)} fps · ${LEVELS[state.level].name}${state.autoQ ? " (auto)" : ""}` +
    (DEBUG ? ` · track ${state.detMs.toFixed(0)}ms · draw ${(state.drawMs || 0).toFixed(0)}ms` : "");
}

function safeBottom() {
  return $("safeb").offsetHeight; // height of the iPhone's home-bar area
}
function drawPreview(dpr) { // small camera picture in the corner
  const W = canvas.width, H = canvas.height, vw = video.videoWidth, vh = video.videoHeight;
  const pw = Math.round(Math.min(W, H) * 0.25), ph = Math.round(pw * vh / vw);
  const x = Math.round(12 * dpr), y = H - ph - Math.round(14 * dpr) - safeBottom() * dpr;
  state.previewBox = [x / dpr, y / dpr, pw / dpr, ph / dpr];
  ctx.save();
  ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, pw, ph, 10 * dpr) : ctx.rect(x, y, pw, ph); ctx.clip();
  if (state.facing === "user") { ctx.translate(x + pw, y); ctx.scale(-1, 1); } else ctx.translate(x, y);
  ctx.drawImage(video, 0, 0, pw, ph);
  if (state.showDots) {
    const dot = (l, c, r) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(l.x * pw, l.y * ph, r, 0, 7); ctx.fill(); };
    if (state.fr && state.fr.faceLandmarks && state.fr.faceLandmarks[0]) state.fr.faceLandmarks[0].forEach((l, i) => i % 4 || dot(l, "#ff0", dpr * 0.8));
    if (state.pr && state.pr.landmarks && state.pr.landmarks[0]) state.pr.landmarks[0].forEach(l => (l.visibility ?? 0) > 0.5 && dot(l, "#0f0", dpr * 2.2));
    if (state.hr && state.hr.landmarks) state.hr.landmarks.forEach(h => h.forEach(l => dot(l, "#f0f", dpr * 1.6)));
  }
  ctx.restore();
  ctx.strokeStyle = "rgba(255,255,255,0.7)"; ctx.lineWidth = 2 * dpr;
  ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, pw, ph, 10 * dpr) : ctx.rect(x, y, pw, ph); ctx.stroke();
}

function setLevel(l, auto = false) {
  state.level = clamp(l, 0, LEVELS.length - 1);
  if (!auto) state.autoQ = false;
  avatar.reset();
  view.dirty = true;
  toast(`Quality: ${LEVELS[state.level].name}${auto ? " (auto, to keep it smooth)" : ""}`);
}

async function savePhoto() {
  canvas.toBlob(async blob => {
    const file = new File([blob], `avatar-${Date.now()}.png`, { type: "image/png" });
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try { await navigator.share({ files: [file], title: "My 3D avatar" }); return; } catch (e) { /* cancelled */ }
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = file.name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    toast("Picture saved");
  }, "image/png");
}

// ---------- controls
const actions = {
  spin: () => { view.spin = !view.spin; toast(view.spin ? "Auto-spin on" : "Auto-spin off"); },
  reset: () => { Object.assign(view, { yaw: 0, pitch: 0, zoom: 1, spin: false, dirty: true }); },
  theme: () => { state.themeIdx = (state.themeIdx + 1) % THEMES.length; view.dirty = true; toast(`Theme: ${THEMES[state.themeIdx].name}`); },
  flip: async () => {
    state.facing = state.facing === "user" ? "environment" : "user";
    try { await startCamera(); toast(state.facing === "user" ? "Front camera" : "Back camera"); }
    catch (e) { toast("Couldn't switch camera"); state.facing = state.facing === "user" ? "environment" : "user"; }
  },
  cam: () => { state.showCam = !state.showCam; view.dirty = true; toast(state.showCam ? "Camera preview on" : "Camera preview off"); },
  dots: () => { state.showDots = !state.showDots; if (state.showDots) state.showCam = true; view.dirty = true; toast(state.showDots ? "Tracking dots on" : "Tracking dots off"); },
  photo: savePhoto,
  quality: () => setLevel((state.level + 1) % LEVELS.length),
};
document.querySelectorAll("[data-act]").forEach(b => b.addEventListener("click", e => { e.stopPropagation(); actions[b.dataset.act](); }));
$("startBtn").addEventListener("click", start);

const pointers = new Map();
let pinch = null, lastTap = 0;
canvas.addEventListener("pointerdown", e => {
  const b = state.showCam && state.previewBox;
  if (b && e.clientX >= b[0] && e.clientX <= b[0] + b[2] && e.clientY >= b[1] && e.clientY <= b[1] + b[3]) {
    actions.cam(); return; // tap the little camera picture to hide it
  }
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = { d: dist(a, b), z: view.zoom }; }
  const t = performance.now();
  if (pointers.size === 1 && t - lastTap < 300) actions.reset();
  lastTap = t;
});
canvas.addEventListener("pointermove", e => {
  if (!pointers.has(e.pointerId)) return;
  const prev = pointers.get(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 1) {
    view.yaw = (view.yaw + (e.clientX - prev[0]) * 0.5) % 360;
    view.pitch = clamp(view.pitch - (e.clientY - prev[1]) * 0.5, -80, 80);
    view.dirty = true;
  } else if (pointers.size === 2 && pinch) {
    const [a, b] = [...pointers.values()];
    view.zoom = clamp(pinch.z * dist(a, b) / pinch.d, 0.4, 5);
    view.dirty = true;
  }
});
const up = e => { pointers.delete(e.pointerId); if (pointers.size < 2) pinch = null; };
canvas.addEventListener("pointerup", up);
canvas.addEventListener("pointercancel", up);
canvas.addEventListener("wheel", e => { e.preventDefault(); view.zoom = clamp(view.zoom * Math.exp(-e.deltaY * 0.0015), 0.4, 5); view.dirty = true; }, { passive: false });
window.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  const map = { " ": "spin", r: "reset", c: "theme", v: "cam", l: "dots", p: "photo", q: "quality" };
  if (map[k]) { e.preventDefault(); actions[map[k]](); }
  if (k === "a" || k === "arrowleft") view.yaw -= 15;
  if (k === "d" || k === "arrowright") view.yaw += 15;
  if (k === "w" || k === "arrowup") view.pitch = clamp(view.pitch - 10, -80, 80);
  if (k === "s" || k === "arrowdown") view.pitch = clamp(view.pitch + 10, -80, 80);
  if (k === "+" || k === "=") setLevel(state.level - 1);
  if (k === "-") setLevel(state.level + 1);
  view.dirty = true;
});
window.addEventListener("resize", () => { view.dirty = true; });

// Offline support / install as an app.
if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost")) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
