-- Volume for each car model, remembered between sessions. It multiplies what the mod already plays, so the
-- [AUDIO_VOLUME] section in a car's own config, and any sound script it has, keep working underneath.

local STEP = 5        -- percent
local BUTTON = 24     -- width and height of the - and + buttons
local GAP = 4
local WHITE = rgbm(1, 1, 1, 1)

local GROUPS = {
  { key = 'engine', format = 'Engine %.0f%%', channels = { ac.AudioChannel.Engine, ac.AudioChannel.Transmission } },
  { key = 'other', format = 'Tyres and wind %.0f%%',
    channels = { ac.AudioChannel.Tyres, ac.AudioChannel.Wind, ac.AudioChannel.Dirt } },
}

local carID = ac.getCarID(0)
local carName = ac.getCarName(0) or carID
local savedByID = {}

-- Percentages for a car model. Writing to the table saves it.
local function savedFor(id)
  savedByID[id] = savedByID[id] or ac.storage({ engine = 100, other = 100 }, id .. '.')
  return savedByID[id]
end

-- Other cars on track get their saved volume too, so a loud mod is quiet when somebody else drives it.
local function apply()
  for i = 0, ac.getSim().carsCount - 1 do
    local id = ac.getCarID(i)
    if id then
      for _, group in ipairs(GROUPS) do
        for _, channel in ipairs(group.channels) do
          ac.setAudioVolume(channel, savedFor(id)[group.key] / 100, i)
        end
      end
    end
  end
end

local function setPercent(group, percent)
  savedFor(carID)[group.key] = math.max(0, math.min(100, math.floor(percent + 0.5)))
  apply()
end

local function nameRow(width)
  local from = ui.getCursor()
  ui.dummy(vec2(width, 18))
  ui.drawTextClipped(carName, from, from + vec2(width, 18), WHITE, vec2(0, 0.5), true)
  if ui.itemHovered() then ui.setTooltip(carName) end
end

local function volumeRow(group, width)
  local percent = savedFor(carID)[group.key]
  ui.pushButtonRepeat(true)
  if ui.button('-##less' .. group.key, vec2(BUTTON, BUTTON)) then setPercent(group, percent - STEP) end
  ui.sameLine(0, GAP)
  ui.setNextItemWidth(width - 2 * (BUTTON + GAP))
  local value, moved = ui.slider('##' .. group.key, percent, 0, 100, group.format)
  if moved then setPercent(group, value) end
  ui.sameLine(0, GAP)
  if ui.button('+##more' .. group.key, vec2(BUTTON, BUTTON)) then setPercent(group, percent + STEP) end
  ui.popButtonRepeat()
end

function script.windowMain()
  local width = ui.availableSpaceX()
  nameRow(width)
  for _, group in ipairs(GROUPS) do volumeRow(group, width) end
end

apply()
