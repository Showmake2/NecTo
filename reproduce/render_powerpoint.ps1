param([Parameter(Mandatory=$true)][string]$Pptx)
$ErrorActionPreference='Stop'
$figurePath=[IO.Path]::GetFullPath($Pptx)
$figureBase=[IO.Path]::Combine([IO.Path]::GetDirectoryName($figurePath),[IO.Path]::GetFileNameWithoutExtension($figurePath))
$figureApp=New-Object -ComObject PowerPoint.Application
$figureDeck=$null
try {
  $figureDeck=$figureApp.Presentations.Open($figurePath,0,0,0)
  $figureHeight=[int][Math]::Round(3600*$figureDeck.PageSetup.SlideHeight/$figureDeck.PageSetup.SlideWidth)
  $figureDeck.Slides.Item(1).Export($figureBase+'.png','PNG',3600,$figureHeight)
  $figureDeck.SaveAs($figureBase+'.pdf',32)
} finally {
  if($null -ne $figureDeck){$figureDeck.Close();[void][Runtime.InteropServices.Marshal]::ReleaseComObject($figureDeck)}
  [void][Runtime.InteropServices.Marshal]::ReleaseComObject($figureApp)
}
