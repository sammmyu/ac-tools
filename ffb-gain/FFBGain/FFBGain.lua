-- Force feedback gain for the player's car. The game keeps the value per car in cfg/user_ff.ini, as it does
-- for its own Force Feedback app, so there is nothing to save here.

local MAX_PERCENT = 200
local BUTTON = 24     -- width and height of the - and + buttons
local GAP = 4
local CLIP_HOLD = 0.5 -- seconds CLIP stays up, as most clipping is too short to see

local RED = rgbm(0.75, 0, 0, 1)
local GREY = rgbm(1, 1, 1, 0.55)
local WHITE = rgbm(1, 1, 1, 1)
local BAR_BACK = rgbm(0, 0, 0, 0.5)

local car = ac.getCar(0)
local carName = ac.getCarName(0) or ''
local clipLeft = 0

local function setPercent(percent)
  ac.setFFBMultiplier(math.max(0, math.min(MAX_PERCENT, percent)) / 100)
end

-- Steps land on whole numbers: 19.2% goes to 20 or 18.
local function step(by)
  setPercent(math.floor(car.ffbMultiplier * 100 + 0.5) + by)
end

local function nameRow(width)
  local from = ui.getCursor()
  ui.dummy(vec2(width, 18))
  ui.drawTextClipped(carName, from, from + vec2(width, 18), WHITE, vec2(0, 0.5), true)
  if ui.itemHovered() then ui.setTooltip(carName) end
end

local function gainRow(width)
  ui.pushButtonRepeat(true)
  if ui.button('-##less', vec2(BUTTON, BUTTON)) then step(-1) end
  ui.sameLine(0, GAP)
  ui.setNextItemWidth(width - 2 * (BUTTON + GAP))
  local value, moved = ui.slider('##gain', car.ffbMultiplier * 100, 0, MAX_PERCENT, 'FFB %.0f%%')
  if moved then setPercent(value) end
  ui.sameLine(0, GAP)
  if ui.button('+##more', vec2(BUTTON, BUTTON)) then step(1) end
  ui.popButtonRepeat()
end

-- How much of the wheel's range the game is asking for. At 100% it clips.
local function forceRow(width, dt)
  local force = math.abs(car.ffbFinal)
  clipLeft = force >= 1 and CLIP_HOLD or math.max(0, clipLeft - dt)
  local clipping = clipLeft > 0

  local from = ui.getCursor()
  ui.dummy(vec2(width, 16))
  ui.drawRectFilled(from, from + vec2(width, 16), BAR_BACK)
  ui.drawRectFilled(from, from + vec2(width * math.min(1, force), 16), clipping and RED or GREY)
  ui.drawTextClipped(clipping and 'CLIP' or 'Force', from, from + vec2(width, 16), WHITE, vec2(0.5, 0.5))
end

function script.windowMain(dt)
  local width = ui.availableSpaceX()
  nameRow(width)
  gainRow(width)
  forceRow(width, dt)
end
